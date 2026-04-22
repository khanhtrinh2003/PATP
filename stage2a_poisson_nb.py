"""Stage 2A: Poisson + NegBin only (fast)."""
import os, sys, pickle, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design, fit_poisson, fit_negbin

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables")
with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)
freq_train = st["freq_train"]; freq_test = st["freq_test"]
ref_levels = st["ref_levels"]; FEATURES = st["features"]

X_tr, names = build_design(freq_train, FEATURES, ref_levels=ref_levels)
X_te, _ = build_design(freq_test, FEATURES, ref_levels=ref_levels)
off_tr = np.log(freq_train["Exposure"].values)
off_te = np.log(freq_test["Exposure"].values)
y_tr = freq_train["ClaimNb"].values.astype(float)

t0 = time.time()
pois = fit_poisson(y_tr, X_tr, offset=off_tr, names=names)
print(f"Poisson AIC={pois.aic:.1f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": pois.coef_, "std.error": pois.se_}).to_csv(
    os.path.join(TABLES, "tp2_freq_poisson_coefficients.csv"), index=False)

t0 = time.time()
nb = fit_negbin(y_tr, X_tr, offset=off_tr, names=names)
print(f"NegBin AIC={nb.aic:.1f} theta={nb.theta:.3f} ({time.time()-t0:.1f}s)")
pd.DataFrame({"term": names, "estimate": nb.coef_, "std.error": nb.se_}).to_csv(
    os.path.join(TABLES, "tp2_freq_negbin_coefficients.csv"), index=False)

pred_pois = pois.predict(X_te, offset=off_te)
pred_nb = nb.predict(X_te, offset=off_te)
np.savez(os.path.join(ROOT, "state_pois_nb.npz"),
         pois_coef=pois.coef_, nb_coef=nb.coef_, nb_theta=nb.theta,
         pois_llf=pois.llf, pois_aic=pois.aic, pois_bic=pois.bic, pois_dev=pois.deviance,
         nb_llf=nb.llf, nb_aic=nb.aic, nb_bic=nb.bic, nb_dev=nb.deviance,
         pred_pois_te=pred_pois, pred_nb_te=pred_nb,
         names=np.array(names, dtype=object))
print("Stage 2A DONE")
