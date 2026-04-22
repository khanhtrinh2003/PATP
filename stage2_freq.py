"""
Stage 2 - TP2: Modèles de fréquence (4 modèles)
Poisson, NegBin, ZIP, Hurdle.
"""
import os, sys, pickle, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design, fit_poisson, fit_negbin, fit_zip, fit_hurdle

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables"); FIGURES = os.path.join(ROOT, "figures")
sns.set_theme(style="whitegrid", context="notebook", palette="muted")

with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)
freq_train = st["freq_train"]; freq_test = st["freq_test"]
ref_levels = st["ref_levels"]; FEATURES = st["features"]

X_tr, names = build_design(freq_train, FEATURES, ref_levels=ref_levels)
X_te, _ = build_design(freq_test, FEATURES, ref_levels=ref_levels)
off_tr = np.log(freq_train["Exposure"].values)
off_te = np.log(freq_test["Exposure"].values)
y_tr = freq_train["ClaimNb"].values.astype(float)
y_te = freq_test["ClaimNb"].values.astype(float)
print(f"train X={X_tr.shape}, test X={X_te.shape}")

# Poisson
t0 = time.time()
pois = fit_poisson(y_tr, X_tr, offset=off_tr, names=names)
print(f"Poisson: AIC={pois.aic:.1f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": pois.coef_, "std.error": pois.se_}).to_csv(
    os.path.join(TABLES, "tp2_freq_poisson_coefficients.csv"), index=False)

# NegBin
t0 = time.time()
nb = fit_negbin(y_tr, X_tr, offset=off_tr, names=names)
print(f"NegBin: AIC={nb.aic:.1f} theta={nb.theta:.3f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": nb.coef_, "std.error": nb.se_}).to_csv(
    os.path.join(TABLES, "tp2_freq_negbin_coefficients.csv"), index=False)

# ZIP (EM)
t0 = time.time()
zip_m = fit_zip(y_tr.astype(int), X_tr, X_tr, offset=off_tr,
                names_count=names, names_zero=names, max_iter=25)
print(f"ZIP: AIC={zip_m.aic:.1f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": zip_m.beta_count, "std.error": zip_m.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_count_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": zip_m.beta_zero, "std.error": zip_m.se_zero}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_zero_coefficients.csv"), index=False)

# Hurdle
t0 = time.time()
hurd = fit_hurdle(y_tr.astype(int), X_tr, X_tr, offset=off_tr,
                  names_hurdle=names, names_count=names, max_iter=40)
print(f"Hurdle: AIC={hurd.aic:.1f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": hurd.beta_hurdle, "std.error": hurd.se_hurdle}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_hurdle_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": hurd.beta_count, "std.error": hurd.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_count_coefficients.csv"), index=False)

# GOF
gof = pd.DataFrame([
    {"model":"Poisson","logLik":float(pois.llf),"AIC":float(pois.aic),"BIC":float(pois.bic),
     "deviance":float(pois.deviance),"n_params":int(pois.k)},
    {"model":"NegBin","logLik":float(nb.llf),"AIC":float(nb.aic),"BIC":float(nb.bic),
     "deviance":float(nb.deviance),"n_params":int(nb.k+1)},
    {"model":"ZIP","logLik":float(zip_m.llf),"AIC":float(zip_m.aic),"BIC":float(zip_m.bic),
     "deviance":np.nan,"n_params":int(zip_m.k_count+zip_m.k_zero)},
    {"model":"Hurdle","logLik":float(hurd.llf),"AIC":float(hurd.aic),"BIC":float(hurd.bic),
     "deviance":np.nan,"n_params":int(hurd.beta_hurdle.size+hurd.beta_count.size)},
])
gof.to_csv(os.path.join(TABLES, "tp2_freq_gof.csv"), index=False)
print(gof.round(2).to_string(index=False))

# Test predictions
pred_pois = pois.predict(X_te, offset=off_te)
pred_nb = nb.predict(X_te, offset=off_te)
pred_zip = zip_m.predict(X_te, X_te, offset_c=off_te)
pred_hurd = hurd.predict(X_te, X_te, offset_c=off_te)

def _rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
def _mae(a,b): return float(np.mean(np.abs(a-b)))

exp_te = freq_test["Exposure"].values
metrics = pd.DataFrame([
    ("Poisson", _rmse(y_te,pred_pois), _mae(y_te,pred_pois), pred_pois.sum(), y_te.sum()),
    ("NegBin",  _rmse(y_te,pred_nb),   _mae(y_te,pred_nb),   pred_nb.sum(),   y_te.sum()),
    ("ZIP",     _rmse(y_te,pred_zip),  _mae(y_te,pred_zip),  pred_zip.sum(),  y_te.sum()),
    ("Hurdle",  _rmse(y_te,pred_hurd), _mae(y_te,pred_hurd), pred_hurd.sum(), y_te.sum()),
], columns=["model","RMSE","MAE","sum_predicted","sum_observed"])
metrics["SP_ratio"] = metrics["sum_observed"] / metrics["sum_predicted"]
metrics["emp_freq_annual"] = y_te.sum() / exp_te.sum()
metrics["pred_freq_annual"] = metrics["sum_predicted"] / exp_te.sum()
metrics.to_csv(os.path.join(TABLES, "tp2_freq_test_metrics.csv"), index=False)
print(metrics.round(4).to_string(index=False))

# Calibration by decile (Poisson for ranking)
dec = pd.qcut(pred_pois / np.clip(exp_te, 1e-9, None), 10, duplicates="drop", labels=False)
obs_decile = pd.Series(y_te).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()
d_pois = pd.Series(pred_pois).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()
d_nb = pd.Series(pred_nb).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()
d_zip = pd.Series(pred_zip).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()
d_hurd = pd.Series(pred_hurd).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()

fig, ax = plt.subplots(figsize=(9,5))
ax.plot(obs_decile.index, obs_decile, "o-", label="Empirique (test)", color="black", lw=2)
ax.plot(d_pois.index, d_pois, "s--", label="Poisson", alpha=.8)
ax.plot(d_nb.index, d_nb, "^--", label="NegBin", alpha=.8)
ax.plot(d_zip.index, d_zip, "d--", label="ZIP", alpha=.8)
ax.plot(d_hurd.index, d_hurd, "x--", label="Hurdle", alpha=.8)
ax.set_xlabel("Décile de risque (Poisson)"); ax.set_ylabel("Fréquence annualisée")
ax.set_title("Calibration fréquence - test set"); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "tp2_freq_calibration_by_decile.png"), dpi=110, bbox_inches="tight")
plt.close()

# Persist for stage 3
with open(os.path.join(ROOT, "state_freq.pkl"), "wb") as f:
    pickle.dump({
        "pois_coef": pois.coef_, "nb_coef": nb.coef_, "nb_theta": nb.theta,
        "zip_count": zip_m.beta_count, "zip_zero": zip_m.beta_zero,
        "hurd_hurdle": hurd.beta_hurdle, "hurd_count": hurd.beta_count,
        "names": names,
        "pred_pois_te": pred_pois, "pred_nb_te": pred_nb,
        "pred_zip_te": pred_zip, "pred_hurd_te": pred_hurd,
    }, f)

print("=== STAGE 2 DONE ===")
