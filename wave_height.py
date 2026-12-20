import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.vector_ar.var_model import VAR
from arch import arch_model


# Collection
ds = xr.open_dataset("./hossegor_waves_full.nc")
point = ds.sel(latitude=43.66721, longitude=-1.44391, method="nearest")


# Preprocessing
df = point[list(ds.data_vars)].to_dataframe().reset_index()
df = df.set_index("time")
df.index = pd.DatetimeIndex(df.index, freq="h")
df = df.drop(columns=[c for c in ["latitude", "longitude"] if c in df.columns])
df = df.rename(columns={"VHM0": "wave_height_m"})
dir_cols = ["VMDR", "VMDR_SW1", "VMDR_SW2", "VMDR_WW", "VPED"]
for c in dir_cols:
    rad = np.deg2rad(df[c])
    df[c + "_sin"] = np.sin(rad)
    df[c + "_cos"] = np.cos(rad)
df = df.drop(columns=dir_cols)

df_train = df[:"2023"]
df_test  = df["2024":]


# Model training
arima_result = ARIMA(df_train["wave_height_m"], order=(2, 0, 1)).fit()

resid_full = arima_result.apply(df["wave_height_m"]).resid * 10
ag_res = arch_model(resid_full, mean="zero", vol="garch", p=1, q=1, dist="t") \
             .fit(last_obs=df_test.index[0], disp="off")

var_cols   = list(df.columns)
var_result = VAR(df_train[var_cols]).fit(maxlags=6, ic="bic")
p          = var_result.k_ar


# Rolling Evaluation
h = 24
n_windows = len(df_test) // h

ag_var = ag_res.forecast(horizon=h, start=df_train.index[-1], reindex=True).variance / 100
nu     = ag_res.params.iloc[-1]
q_t    = stats.t.ppf(0.975, nu) * np.sqrt((nu - 2) / nu)
psi = ArmaProcess(np.r_[1, -arima_result.arparams], np.r_[1, arima_result.maparams]).arma2ma(lags=h)
Psi = np.array([[psi[k - m] if m <= k else 0.0 for m in range(h)] for k in range(h)])

records = []
for i in range(n_windows):
    start = i * h
    origin = df_train.index[-1] if start == 0 else df_test.index[start - 1]
    last_known = df["wave_height_m"].loc[origin]

    hist_var = pd.concat([df_train[var_cols], df_test[var_cols].iloc[:start]])
    fc_ar  = arima_result.apply(hist_var["wave_height_m"]).get_forecast(steps=h).summary_frame(alpha=0.05)
    se_ag  = np.sqrt((Psi**2) @ ag_var.loc[origin].values)
    fc_var = var_result.forecast(hist_var.values[-p:], steps=h)
    fc_var = pd.DataFrame(fc_var, columns=var_cols)["wave_height_m"]

    for j in range(h):
        base = {"time": df_test.index[start + j],
                "actual": df_test["wave_height_m"].iloc[start + j],
                "step_ahead": j + 1}
        records.append({**base, "mean": last_known,          "model": "Persistence"})
        records.append({**base, "mean": fc_ar["mean"].iloc[j],
                        "lower_95": fc_ar["mean_ci_lower"].iloc[j],
                        "upper_95": fc_ar["mean_ci_upper"].iloc[j], "model": "ARIMA(2,0,1)"})
        records.append({**base, "mean": fc_ar["mean"].iloc[j],
                        "lower_95": fc_ar["mean"].iloc[j] - q_t * se_ag[j],
                        "upper_95": fc_ar["mean"].iloc[j] + q_t * se_ag[j], "model": "ARIMA(2,0,1)-GARCH(1,1)"})
        records.append({**base, "mean": fc_var.iloc[j],      "model": "VAR(3)"})

eval_df = pd.DataFrame(records).set_index("time")
eval_df["se"] = (eval_df["actual"] - eval_df["mean"]) ** 2
eval_df["ae"] = (eval_df["actual"] - eval_df["mean"]).abs()

# Point forecasts
pt = eval_df[eval_df["model"] != "ARIMA(2,0,1)-GARCH(1,1)"]
pt.groupby(["model", "step_ahead"])["se"].mean().apply(np.sqrt).unstack("model").plot()
plt.xlabel("Forecast horizon (h)")
plt.ylabel("RMSE")
plt.tight_layout()
plt.show()

# Interval forecasts
models = ["ARIMA(2,0,1)", "ARIMA(2,0,1)-GARCH(1,1)"]
alpha  = 0.05
iv_df = eval_df[eval_df["model"].isin(models)].copy()
iv_df["score"]  = ((iv_df["upper_95"] - iv_df["lower_95"])
                + (2/alpha) * (iv_df["lower_95"] - iv_df["actual"]).clip(lower=0)
                + (2/alpha) * (iv_df["actual"] - iv_df["upper_95"]).clip(lower=0))
iv_df["regime"] = pd.qcut(iv_df["actual"], 3, labels=["calm", "mid", "storm"])

m = iv_df.groupby(["regime", "step_ahead", "model"], observed=True)["score"].mean().unstack("model")

print(m[m.index.get_level_values("step_ahead").isin([1, 3, 6, 12, 24])])
ratio = (m["ARIMA(2,0,1)-GARCH(1,1)"] / m["ARIMA(2,0,1)"]).unstack("regime")
ratio.plot()
plt.axhline(1, color="k", ls="--", lw=0.8)
plt.xlabel("Forecast horizon (h)")
plt.ylabel("Winkler ratio")
plt.tight_layout()
plt.show()
