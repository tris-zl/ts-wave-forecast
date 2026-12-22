# Short-term wave height forecasting at Hossegor

24-hour forecasts of the significant wave height at Hossegor, France, from endogenous wave variables only
(Persistence, ARIMA, VAR, ARIMA-GARCH-X), with heteroscedastic prediction intervals.
Training period 2020-2023, test period 2024.

## Where to find what

| File | Purpose |
|---|---|
| `wave_height.ipynb` | Data, model selection, fitting and evaluation |
| `forecast.py` | Forecast for any date and model, with a plot (`python forecast.py 2024-03-15T12:00 ARIMA-GARCH-X`) |
| `test_forecast.py` | Unit tests for `forecast.py` (synthetic data, no download needed) |
| `results/` | CSV files written by the notebook (not tracked in git; created on a run) |
| `pyproject.toml`, `uv.lock` | Pinned dependencies (Python 3.13) |

## Running the notebook

1. **Environment** (`uv` installs the exact versions from `uv.lock`):
   ```
   uv sync
   ```
2. **Data.** The hourly wave reanalysis (`cmems_mod_ibi_wav_my_0.027deg_PT1H-i`, Copernicus Marine) is not stored in the repository.
   Register for free at https://data.marine.copernicus.eu/register and run `uv run copernicusmarine login`.
   Then uncomment the download cell under "Data Collection" in the notebook. It saves `hossegor_waves_full.nc`
   (2020-01-01 to 2025-01-01, a box around Hossegor); the notebook uses the grid point nearest to 43.66721°N, 1.44391°W.
3. **Run** all cells of `wave_height.ipynb` (Restart and Run All, about 10 minutes; the rolling-origin evaluation over 8,762 hourly forecast origins takes most of it).
   No random numbers are used, so the results are deterministic.
4. **Outputs** in `results/`:
   - `point_by_horizon.csv`: RMSE and MAE per model and horizon
   - `by_regime.csv` and `overall.csv`: interval Winkler score, width and coverage per volatility regime and overall

## Notebook sections

| Section | Content |
|---|---|
| Data Collection, Data Preprocessing | download (commented out), grid point, sine/cosine of the directions, train split |
| EDA | plots of the series, ADF test of all variables |
| Model Selection & Training | ARIMA, VAR, plain GARCH (shows the integration), ARIMA-GARCH-X. The order selections (auto_arima, VAR lag order, GARCH-X BIC grid) are commented out and followed by an explicit fit; uncomment them to rerun |
| Evaluation | fitted models applied to the full period, rolling-origin loop, point results, interval results, plots |

## Notes

- `forecast.py` keeps its own data copy (`hossegor_waves_cache.nc`, downloaded on first use up to the end of the dataset)
  and its own fitted models (`fitted_models.pkl`). It does not touch the notebook's data file or `results/`.
- The Copernicus catalogue can be updated with newer dataset versions, so a new download can give slightly different numbers.
- Tests: `uv run python -m unittest -v`.
