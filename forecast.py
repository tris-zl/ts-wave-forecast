"""Pseudo-forecast of the significant wave height at Hossegor for a given forecast origin.

forecast(date, model) creates the 24-hour point forecast of one model (Persistence, ARIMA, VAR or
ARIMA-GARCH-X), the 95% prediction interval for ARIMA and ARIMA-GARCH-X, and plots the forecast with
its uncertainty band. All models are fitted on 2020-2023 (settings at the top of this file).

Data: on first use, all available data up to now are downloaded from Copernicus Marine and stored in
DATA_FILE. Later, the local data are used, and only the missing hours are downloaded if the requested
origin is not yet covered. Before each download, the catalogue is asked which period the dataset covers,
so nothing is downloaded for an origin beyond its end.

Run with: python forecast.py 2024-03-15T12:00 ARIMA-GARCH-X
"""
import argparse
import pickle
import tempfile
from pathlib import Path

import copernicusmarine
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import optimize, stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.vector_ar.var_model import VAR


# ---------------------------------------------------------------- configuration

# data
DATA_FILE  = Path("hossegor_waves_cache.nc")
DATASET_ID = "cmems_mod_ibi_wav_my_0.027deg_PT1H-i"
BOX        = dict(minimum_longitude=-1.6940, maximum_longitude=-1.3050,
                  minimum_latitude=43.5561, maximum_latitude=43.7783)
LAT, LON   = 43.66721, -1.44391
DATA_START = pd.Timestamp("2020-01-01")
DIR_COLS   = ["VMDR", "VMDR_SW1", "VMDR_SW2", "VMDR_WW", "VPED"]

# models
MODEL_FILE  = Path("fitted_models.pkl")
TRAIN_END   = "2023"
TEST_START  = "2024-01-01"
ARIMA_ORDER = (2, 0, 1)
VAR_LAGS    = 3
N_ARCH, N_GARCH = 2, 0
CM          = 100

# forecast
MODELS        = ["Persistence", "ARIMA", "VAR", "ARIMA-GARCH-X"]
H             = 24
ALPHA         = 0.05
HISTORY_HOURS = 48


# ---------------------------------------------------------------- data

def fetch_data(start, end):
    """Download the hourly data between start and end from Copernicus Marine."""
    with tempfile.TemporaryDirectory() as folder:
        copernicusmarine.subset(
            dataset_id=DATASET_ID, **BOX,
            start_datetime=start.isoformat(), end_datetime=end.isoformat(),
            output_filename="download.nc", output_directory=folder,
        )
        with xr.open_dataset(Path(folder) / "download.nc") as ds:
            return ds.load()


def available_period():
    """First and last hour of the dataset according to the Copernicus Marine catalogue (nothing is downloaded)."""
    catalogue = copernicusmarine.describe(dataset_id=DATASET_ID, disable_progress_bar=True)
    part = catalogue.products[0].datasets[0].versions[0].parts[0]
    time = next(c for s in part.services for v in s.variables for c in v.coordinates if c.coordinate_id == "time")
    return pd.to_datetime(time.minimum_value, unit="ms"), pd.to_datetime(time.maximum_value, unit="ms")


def load_dataset(origin):
    """Local data; the missing hours are downloaded first if the origin is not covered yet."""
    ds = None
    if DATA_FILE.exists():
        with xr.open_dataset(DATA_FILE) as f:
            ds = f.load()

    if ds is None or origin > pd.Timestamp(ds.time.values[-1]):
        try:
            first, last = available_period()
            if origin > last:      # the dataset does not reach the origin yet
                return ds
            start = DATA_START if ds is None else pd.Timestamp(ds.time.values[-1]) + pd.Timedelta(hours=1)
            end   = min(pd.Timestamp.now().floor("h"), last)
            new = fetch_data(max(start, first), end)
            ds  = new if ds is None else xr.concat([ds, new], dim="time")
            ds.to_netcdf(DATA_FILE)
        except Exception as error:
            print(f"Could not download data from Copernicus Marine: {error}")
    return ds


def to_dataframe(ds):
    """Wave height and the other variables at the grid point of Hossegor (as in the notebook)."""
    point = ds.sel(latitude=LAT, longitude=LON, method="nearest")
    df = point[list(ds.data_vars)].to_dataframe().reset_index()
    df = df.set_index("time")
    df.index = pd.DatetimeIndex(df.index, freq="h")
    df = df.drop(columns=[c for c in ["latitude", "longitude"] if c in df.columns])
    df = df.rename(columns={"VHM0": "wave_height_m"})
    for c in DIR_COLS:
        rad = np.deg2rad(df[c])
        df[c + "_sin"] = np.sin(rad)
        df[c + "_cos"] = np.cos(rad)
    return df.drop(columns=DIR_COLS)


# ---------------------------------------------------------------- models

def garchx_variance(par, err, mu2, start_var):
    """Conditional variance of the errors (in cm) of the GARCH-X, filtered over the whole series."""
    omega, arch_coefs, garch_coefs, x_coef = par[0], par[1:1 + N_ARCH], par[1 + N_ARCH:-1], par[-1]
    var = np.full(len(err), start_var)
    for t in range(max(N_ARCH, N_GARCH), len(err)):
        var[t] = (omega + arch_coefs @ err[t - N_ARCH:t][::-1] ** 2
                  + garch_coefs @ var[t - N_GARCH:t][::-1] + x_coef * mu2[t])
    return var


def fit_garchx(err, mu2, start_var):
    """Maximum likelihood fit of the GARCH-X on the training errors."""
    burn_in = max(N_ARCH, N_GARCH)

    def neg_loglik(par):
        var = garchx_variance(par, err, mu2, start_var)[burn_in:]
        return 0.5 * np.sum(np.log(var) + err[burn_in:] ** 2 / var)

    start  = [1.0] + [0.2 / N_ARCH] * N_ARCH + [0.5 / max(N_GARCH, 1)] * N_GARCH + [0.2]
    bounds = [(1e-6, 1e3)] + [(0, 1)] * (N_ARCH + N_GARCH) + [(0, 1e3)]
    fit = optimize.minimize(neg_loglik, start, bounds=bounds, method="SLSQP")
    assert fit.success, "GARCH-X did not converge"
    return fit.x


def fit_models(df_train):
    """Fit ARIMA(2,0,1), VAR(3) and the GARCH-X on the training data."""
    arima = ARIMA(df_train["wave_height_m"], order=ARIMA_ORDER).fit()
    var   = VAR(df_train).fit(VAR_LAGS)

    e_train   = arima.resid.values * CM
    mu2_train = arima.fittedvalues.values ** 2
    start_var = np.mean(e_train ** 2)
    garchx    = fit_garchx(e_train, mu2_train, start_var)
    return arima, var, garchx, start_var


def get_models(df_train):
    """Fitted models from MODEL_FILE; fitted and saved on first use (delete the file to refit)."""
    if MODEL_FILE.exists():
        with MODEL_FILE.open("rb") as f:
            return pickle.load(f)
    models = fit_models(df_train)
    with MODEL_FILE.open("wb") as f:
        pickle.dump(models, f)
    return models


# ---------------------------------------------------------------- forecast

def garchx_interval(arima, garchx, start_var, y, mean):
    """95% interval around the ARIMA forecast `mean`, with the variance forecast of the GARCH-X."""
    omega, arch_coefs, garch_coefs, x_coef = garchx[0], garchx[1:1 + N_ARCH], garchx[1 + N_ARCH:-1], garchx[-1]

    fit   = arima.apply(y)
    e_cm  = fit.resid.values * CM
    var_x = garchx_variance(garchx, e_cm, fit.fittedvalues.values ** 2, start_var)

    sq  = list(e_cm[-N_ARCH:] ** 2)
    sig = list(var_x[len(var_x) - N_GARCH:])
    var_e = np.empty(H)
    for k in range(H):
        var_e[k] = omega + arch_coefs @ sq[::-1][:N_ARCH] + garch_coefs @ sig[::-1][:N_GARCH] + x_coef * mean[k] ** 2
        sq.append(var_e[k])
        sig.append(var_e[k])

    psi = ArmaProcess(np.r_[1, -arima.arparams], np.r_[1, arima.maparams]).arma2ma(lags=H)
    se  = np.sqrt([sum(psi[k - m] ** 2 * var_e[m] for m in range(k + 1)) for k in range(H)]) / CM
    q   = stats.norm.ppf(1 - ALPHA / 2)
    return mean - q * se, mean + q * se


def plot_forecast(y, result, model, origin):
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(y.iloc[-HISTORY_HOURS:], color="black", label="Observed")
    ax.plot(result["actual"], color="black", linestyle=":", label="Observed after origin")
    ax.plot(result["mean"], color="#0072B2", label=f"{model} forecast")
    if "lower_95" in result:
        ax.fill_between(result.index, result["lower_95"], result["upper_95"], color="#0072B2", alpha=0.2,
                        label=f"{1 - ALPHA:.0%} interval")
    ax.axvline(origin, color="grey", linestyle="--", linewidth=0.8, label="Origin")

    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.grid(axis="y", color="lightgrey", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Significant wave height (m)")
    ax.set_title(f"{model} forecast from {origin:%d %b %Y, %H:%M}")
    fig.legend(loc="outside lower center", ncol=5, frameon=False)   # below the plot, never on top of the lines
    plt.show()


def forecast(date, model="ARIMA-GARCH-X"):
    """Forecast the next 24 hours after `date` with `model` and plot it with its uncertainty band."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    origin = pd.Timestamp(date).floor("h")

    ds = load_dataset(origin)
    df = to_dataframe(ds) if ds is not None else None
    if df is None or origin not in df.index:
        last = f" The data end at {df.index[-1]}." if df is not None else ""
        print(f"No data for {origin} in the Copernicus Marine reanalysis yet.{last}")
        return None
    if origin < pd.Timestamp(TEST_START):
        print(f"Note: {origin} lies in the training period, so the forecast is not out-of-sample.")

    arima, var, garchx, start_var = get_models(df[:TRAIN_END])

    history = df.loc[:origin]
    y       = history["wave_height_m"]
    result  = pd.DataFrame(index=pd.date_range(origin + pd.Timedelta(hours=1), periods=H, freq="h"))

    if model == "Persistence":
        result["mean"] = y.iloc[-1]
    elif model == "VAR":
        result["mean"] = var.forecast(history.values[-var.k_ar:], steps=H)[:, list(df.columns).index("wave_height_m")]
    else:
        fc = arima.apply(y).get_forecast(steps=H).summary_frame(alpha=ALPHA)
        result["mean"] = fc["mean"].values
        if model == "ARIMA":
            result["lower_95"], result["upper_95"] = fc["mean_ci_lower"].values, fc["mean_ci_upper"].values
        else:
            result["lower_95"], result["upper_95"] = garchx_interval(arima, garchx, start_var, y, fc["mean"].values)
    result["actual"] = df["wave_height_m"].reindex(result.index)

    plot_forecast(y, result, model, origin)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("date", help="forecast origin, e.g. 2024-03-15T12:00")
    parser.add_argument("model", nargs="?", default="ARIMA-GARCH-X", choices=MODELS)
    args = parser.parse_args()
    forecast(args.date, args.model)
