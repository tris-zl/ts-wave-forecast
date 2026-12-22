"""Unit tests for forecast.py. They use small synthetic data, so they need neither the data files nor a download.

Run with: python -m unittest -v
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

import forecast


def wave_series(start, hours, seed=0):
    """Synthetic wave height: a stationary AR(1) around 1.5 m."""
    rng = np.random.default_rng(seed)
    wave = np.full(hours, 1.5)
    for t in range(1, hours):
        wave[t] = 1.5 + 0.95 * (wave[t - 1] - 1.5) + rng.normal(0, 0.05)
    return pd.Series(wave, index=pd.date_range(start, periods=hours, freq="h"))


def make_dataset(start, hours, seed=0):
    """Synthetic hourly dataset with the variables of the Copernicus product on a 3x3 grid.

    The grid point nearest to (LAT, LON) is the middle one; all other grid points are 10 higher.
    """
    rng = np.random.default_rng(seed)
    wave = wave_series(start, hours, seed)
    columns = {"VHM0": wave.values,
               "VTM10": rng.normal(10, 1, hours),
               "VTPK": rng.normal(12, 1, hours)}
    for name in forecast.DIR_COLS:
        columns[name] = rng.uniform(0, 360, hours)

    def on_grid(values):
        grid = np.tile(values[:, None, None], (1, 3, 3)) + 10
        grid[:, 1, 1] = values
        return (("time", "latitude", "longitude"), grid)

    return xr.Dataset({name: on_grid(values) for name, values in columns.items()},
                      coords={"time": wave.index.values,
                              "latitude": [forecast.LAT - 0.03, forecast.LAT, forecast.LAT + 0.03],
                              "longitude": [forecast.LON - 0.03, forecast.LON, forecast.LON + 0.03]})


class TestGarchxVariance(unittest.TestCase):
    def test_arch_terms(self):
        # var_t = omega + a1 * e_{t-1}^2 + a2 * e_{t-2}^2 + gamma * mu_t^2, the first two values are the start variance
        par = np.array([1.0, 0.3, 0.2, 2.0])
        err = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        var = forecast.garchx_variance(par, err, np.full(5, 0.5), start_var=7.0)
        expected = [7.0, 7.0,
                    1 + 0.3 * 2 ** 2 + 0.2 * 1 ** 2 + 2.0 * 0.5,
                    1 + 0.3 * 3 ** 2 + 0.2 * 2 ** 2 + 2.0 * 0.5,
                    1 + 0.3 * 4 ** 2 + 0.2 * 3 ** 2 + 2.0 * 0.5]
        np.testing.assert_allclose(var, expected)

    def test_garch_term(self):
        # var_t = omega + a1 * e_{t-1}^2 + b1 * var_{t-1} + gamma * mu_t^2
        par = np.array([1.0, 0.3, 0.5, 2.0])
        err = np.array([1.0, 2.0, 3.0])
        with mock.patch.object(forecast, "N_ARCH", 1), mock.patch.object(forecast, "N_GARCH", 1):
            var = forecast.garchx_variance(par, err, np.ones(3), start_var=4.0)
        var1 = 1 + 0.3 * 1 ** 2 + 0.5 * 4.0 + 2.0
        var2 = 1 + 0.3 * 2 ** 2 + 0.5 * var1 + 2.0
        np.testing.assert_allclose(var, [4.0, var1, var2])


class TestFitGarchx(unittest.TestCase):
    def test_recovers_known_parameters(self):
        rng = np.random.default_rng(1)
        n, omega, a1, a2, gamma = 6000, 1.0, 0.3, 0.2, 1.5
        mu2 = rng.uniform(0, 2, n) ** 2
        err = np.zeros(n)
        for t in range(2, n):
            var = omega + a1 * err[t - 1] ** 2 + a2 * err[t - 2] ** 2 + gamma * mu2[t]
            err[t] = np.sqrt(var) * rng.standard_normal()

        par = forecast.fit_garchx(err, mu2, start_var=np.mean(err ** 2))

        np.testing.assert_allclose(par, [omega, a1, a2, gamma], atol=0.3)


class TestGarchxInterval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y = wave_series("2020-01-01", 1000)
        cls.arima = ARIMA(cls.y, order=(2, 0, 1)).fit()
        fit = cls.arima.apply(cls.y)
        cls.e_cm = fit.resid.values * forecast.CM
        cls.mean = fit.get_forecast(steps=forecast.H).predicted_mean.values
        cls.q = stats.norm.ppf(1 - forecast.ALPHA / 2)

    def test_one_and_two_steps_ahead_match_hand_formula(self):
        omega, a1, a2, gamma = 1.0, 0.3, 0.2, 2.0
        lower, upper = forecast.garchx_interval(self.arima, np.array([omega, a1, a2, gamma]), 5.0, self.y, self.mean)
        half_width = (upper - lower) / 2

        var0 = omega + a1 * self.e_cm[-1] ** 2 + a2 * self.e_cm[-2] ** 2 + gamma * self.mean[0] ** 2
        var1 = omega + a1 * var0 + a2 * self.e_cm[-1] ** 2 + gamma * self.mean[1] ** 2   # the future error enters with its variance
        psi1 = self.arima.arparams[0] + self.arima.maparams[0]

        self.assertAlmostEqual(half_width[0], self.q * np.sqrt(var0) / forecast.CM)
        self.assertAlmostEqual(half_width[1], self.q * np.sqrt(var1 + psi1 ** 2 * var0) / forecast.CM)

    def test_interval_is_centered_on_the_forecast(self):
        lower, upper = forecast.garchx_interval(self.arima, np.array([1.0, 0.3, 0.2, 2.0]), 5.0, self.y, self.mean)
        np.testing.assert_allclose((lower + upper) / 2, self.mean)
        self.assertTrue(np.all(upper > lower))

    def test_constant_variance_gives_the_arima_interval(self):
        # no ARCH and no regressor effect: the variance stays at the ARIMA error variance
        par = np.array([self.arima.params["sigma2"] * forecast.CM ** 2, 0.0, 0.0, 0.0])
        lower, upper = forecast.garchx_interval(self.arima, par, 5.0, self.y, self.mean)

        fc = self.arima.apply(self.y).get_forecast(steps=forecast.H).summary_frame(alpha=forecast.ALPHA)
        np.testing.assert_allclose(lower, fc["mean_ci_lower"].values, atol=1e-4)
        np.testing.assert_allclose(upper, fc["mean_ci_upper"].values, atol=1e-4)


class TestToDataframe(unittest.TestCase):
    def setUp(self):
        self.ds = make_dataset("2020-01-01", 50)
        self.df = forecast.to_dataframe(self.ds)

    def test_selects_the_nearest_grid_point(self):
        self.assertLess(self.df["wave_height_m"].max(), 5)   # the other grid points are 10 higher

    def test_renames_wave_height_and_replaces_directions(self):
        self.assertNotIn("VHM0", self.df.columns)
        for name in forecast.DIR_COLS:
            self.assertNotIn(name, self.df.columns)
            self.assertIn(name + "_sin", self.df.columns)
            self.assertIn(name + "_cos", self.df.columns)
        self.assertEqual(len(self.df.columns), 1 + 2 + 2 * len(forecast.DIR_COLS))

    def test_index_is_hourly(self):
        self.assertEqual(self.df.index.freqstr.lower(), "h")
        self.assertEqual(len(self.df), 50)

    def test_directions_become_sine_and_cosine_of_the_angle_in_degrees(self):
        degrees = self.ds["VMDR"].sel(latitude=forecast.LAT, longitude=forecast.LON).values
        np.testing.assert_allclose(self.df["VMDR_sin"], np.sin(np.deg2rad(degrees)))
        np.testing.assert_allclose(self.df["VMDR_cos"], np.cos(np.deg2rad(degrees)))


class TestLoadDataset(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.data_file = Path(self.folder.name) / "cache.nc"
        for name, value in [("DATA_FILE", self.data_file),
                            ("available_period", lambda: (pd.Timestamp("2020-01-01"), pd.Timestamp("2030-01-01")))]:
            patcher = mock.patch.object(forecast, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_first_use_downloads_everything_and_saves_it(self):
        with mock.patch.object(forecast, "fetch_data", side_effect=lambda s, e: make_dataset(s, 100)) as fetch:
            ds = forecast.load_dataset(pd.Timestamp("2020-01-02"))

        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0], forecast.DATA_START)
        self.assertTrue(self.data_file.exists())
        self.assertEqual(len(ds.time), 100)

    def test_covered_origin_uses_local_data(self):
        make_dataset("2020-01-01", 100).to_netcdf(self.data_file)
        with mock.patch.object(forecast, "fetch_data") as fetch:
            ds = forecast.load_dataset(pd.Timestamp("2020-01-02"))

        fetch.assert_not_called()
        self.assertEqual(len(ds.time), 100)

    def test_missing_hours_are_downloaded_and_appended(self):
        make_dataset("2020-01-01", 100).to_netcdf(self.data_file)   # last hour: 2020-01-05 03:00
        with mock.patch.object(forecast, "fetch_data", side_effect=lambda s, e: make_dataset(s, 50)) as fetch:
            ds = forecast.load_dataset(pd.Timestamp("2020-01-06"))

        self.assertEqual(fetch.call_args.args[0], pd.Timestamp("2020-01-05 04:00"))
        times = pd.DatetimeIndex(ds.time.values)
        self.assertEqual(len(times), 150)
        self.assertTrue(times.is_unique and times.is_monotonic_increasing)
        self.assertEqual(len(xr.open_dataset(self.data_file).time), 150)   # saved as well

    def test_failed_download_keeps_local_data_and_prints_a_message(self):
        make_dataset("2020-01-01", 100).to_netcdf(self.data_file)
        output = io.StringIO()
        with mock.patch.object(forecast, "fetch_data", side_effect=RuntimeError("offline")), contextlib.redirect_stdout(output):
            ds = forecast.load_dataset(pd.Timestamp("2020-01-06"))

        self.assertIn("Could not download", output.getvalue())
        self.assertEqual(len(ds.time), 100)

    def test_origin_after_the_dataset_end_is_not_downloaded(self):
        output = io.StringIO()
        with mock.patch.object(forecast, "available_period", return_value=(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-01"))), \
                mock.patch.object(forecast, "fetch_data") as fetch, contextlib.redirect_stdout(output):
            ds = forecast.load_dataset(pd.Timestamp("2020-06-01"))

        fetch.assert_not_called()
        self.assertIsNone(ds)
        self.assertEqual(output.getvalue(), "")   # forecast() reports the missing data
        self.assertFalse(self.data_file.exists())

    def test_download_stops_at_the_dataset_end(self):
        make_dataset("2020-01-01", 100).to_netcdf(self.data_file)   # last hour: 2020-01-05 03:00
        period = (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-01"))
        with mock.patch.object(forecast, "available_period", return_value=period), \
                mock.patch.object(forecast, "fetch_data", side_effect=lambda s, e: make_dataset(s, 50)) as fetch:
            forecast.load_dataset(pd.Timestamp("2020-02-01"))

        self.assertEqual(fetch.call_args.args, (pd.Timestamp("2020-01-05 04:00"), pd.Timestamp("2020-03-01")))

    def test_failed_catalogue_request_prints_a_message_and_does_not_download(self):
        output = io.StringIO()
        with mock.patch.object(forecast, "available_period", side_effect=RuntimeError("offline")), \
                mock.patch.object(forecast, "fetch_data") as fetch, contextlib.redirect_stdout(output):
            ds = forecast.load_dataset(pd.Timestamp("2020-02-01"))

        fetch.assert_not_called()
        self.assertIsNone(ds)
        self.assertIn("Could not download", output.getvalue())

    def test_failed_first_download_returns_none(self):
        with mock.patch.object(forecast, "fetch_data", side_effect=RuntimeError("offline")), contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(forecast.load_dataset(pd.Timestamp("2020-01-06")))


class TestAvailablePeriod(unittest.TestCase):
    def test_reads_the_time_range_from_the_catalogue(self):
        def coordinate(name, minimum, maximum):
            return SimpleNamespace(coordinate_id=name, minimum_value=minimum, maximum_value=maximum)

        no_time  = SimpleNamespace(variables=[])                      # e.g. the file service has no variables
        has_time = SimpleNamespace(variables=[SimpleNamespace(coordinates=[
            coordinate("latitude", 43.0, 44.0), coordinate("time", 0.0, 86_400_000.0)])])   # milliseconds since 1970
        part      = SimpleNamespace(services=[no_time, has_time])
        catalogue = SimpleNamespace(products=[SimpleNamespace(datasets=[SimpleNamespace(versions=[SimpleNamespace(parts=[part])])])])

        with mock.patch.object(forecast.copernicusmarine, "describe", return_value=catalogue) as describe:
            first, last = forecast.available_period()

        self.assertEqual(describe.call_args.kwargs["dataset_id"], forecast.DATASET_ID)
        self.assertEqual((first, last), (pd.Timestamp("1970-01-01"), pd.Timestamp("1970-01-02")))


class TestPlotForecast(unittest.TestCase):
    def setUp(self):
        plt.switch_backend("Agg")
        self.origin = pd.Timestamp("2020-01-03 00:00")
        self.y = wave_series("2020-01-01", 49)
        index = pd.date_range(self.origin + pd.Timedelta(hours=1), periods=forecast.H, freq="h")
        self.result = pd.DataFrame({"mean": 1.5, "actual": np.nan}, index=index)

    def plot(self, result):
        with mock.patch.object(plt, "show"):
            forecast.plot_forecast(self.y, result, "ARIMA", self.origin)
        return plt.gcf()

    def tearDown(self):
        plt.close("all")

    def test_legend_is_outside_the_axes_and_lists_the_interval_only_if_there_is_one(self):
        fig = self.plot(self.result)
        self.assertEqual(fig.axes[0].get_legend(), None)   # no legend on top of the lines
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        self.assertNotIn("95% interval", labels)

        fig = self.plot(self.result.assign(lower_95=1.0, upper_95=2.0))
        self.assertIn("95% interval", [t.get_text() for t in fig.legends[0].get_texts()])


class TestGetModels(unittest.TestCase):
    def test_fits_once_and_loads_afterwards(self):
        with tempfile.TemporaryDirectory() as folder:
            model_file = Path(folder) / "models.pkl"
            fitted = ("arima", "var", [1.0, 2.0], 3.0)
            with mock.patch.object(forecast, "MODEL_FILE", model_file), \
                    mock.patch.object(forecast, "fit_models", return_value=fitted) as fit:
                first  = forecast.get_models("training data")
                second = forecast.get_models("training data")

        fit.assert_called_once_with("training data")
        self.assertEqual(first, fitted)
        self.assertEqual(second, fitted)


class TestForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.ds     = make_dataset("2020-01-01", 1200)   # 50 days; the first 30 are used for training
        cls.last   = pd.DatetimeIndex(cls.ds.time.values)[-1]
        cls.origin = pd.Timestamp("2020-02-10 12:00")
        cls.patches = [
            mock.patch.object(forecast, "TRAIN_END", "2020-01-30"),
            mock.patch.object(forecast, "TEST_START", "2020-01-31"),
            mock.patch.object(forecast, "MODEL_FILE", Path(cls.folder.name) / "models.pkl"),
            mock.patch.object(forecast, "load_dataset", return_value=cls.ds),
            mock.patch.object(forecast, "plot_forecast"),
        ]
        cls.plot = [p.start() for p in cls.patches][-1]   # the models are fitted on the first call and then loaded

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.folder.cleanup()

    def setUp(self):
        self.plot.reset_mock()

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            forecast.forecast(self.origin, "Prophet")

    def test_origin_without_data_prints_a_message_and_returns_none(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = forecast.forecast("2021-01-01", "ARIMA")

        self.assertIsNone(result)
        self.assertIn("No data for", output.getvalue())
        self.plot.assert_not_called()

    def test_persistence_repeats_the_last_observation(self):
        result = forecast.forecast(self.origin, "Persistence")
        last_observed = self.ds["VHM0"].sel(time=self.origin, latitude=forecast.LAT, longitude=forecast.LON).item()

        self.assertEqual(len(result), forecast.H)
        self.assertEqual(result.index[0], self.origin + pd.Timedelta(hours=1))
        self.assertEqual(result.index[-1], self.origin + pd.Timedelta(hours=forecast.H))
        np.testing.assert_allclose(result["mean"], last_observed)
        self.assertNotIn("lower_95", result.columns)
        self.plot.assert_called_once()

    def test_var_has_no_interval(self):
        result = forecast.forecast(self.origin, "VAR")

        self.assertEqual(len(result), forecast.H)
        self.assertNotIn("lower_95", result.columns)

    def test_interval_models_bracket_the_forecast(self):
        for model in ["ARIMA", "ARIMA-GARCH-X"]:
            with self.subTest(model=model):
                result = forecast.forecast(self.origin, model)
                self.assertEqual(len(result), forecast.H)
                self.assertTrue((result["lower_95"] < result["mean"]).all())
                self.assertTrue((result["mean"] < result["upper_95"]).all())

    def test_both_interval_models_share_the_point_forecast(self):
        arima  = forecast.forecast(self.origin, "ARIMA")
        garchx = forecast.forecast(self.origin, "ARIMA-GARCH-X")

        np.testing.assert_allclose(arima["mean"], garchx["mean"])
        self.assertFalse(np.allclose(arima["upper_95"] - arima["lower_95"], garchx["upper_95"] - garchx["lower_95"]))

    def test_actual_values_are_filled_only_where_available(self):
        origin = self.last - pd.Timedelta(hours=10)
        result = forecast.forecast(origin, "ARIMA")

        self.assertTrue(result["actual"].iloc[:10].notna().all())
        self.assertTrue(result["actual"].iloc[10:].isna().all())

    def test_forecast_ignores_data_after_the_origin(self):
        future = self.ds.time > np.datetime64(self.origin)
        altered = self.ds.copy(deep=True)
        altered["VHM0"] = altered["VHM0"].where(~future, 99.0)

        for model in forecast.MODELS:
            with self.subTest(model=model):
                original = forecast.forecast(self.origin, model)
                with mock.patch.object(forecast, "load_dataset", return_value=altered):
                    changed = forecast.forecast(self.origin, model)
                np.testing.assert_allclose(original.drop(columns="actual"), changed.drop(columns="actual"))


if __name__ == "__main__":
    unittest.main()
