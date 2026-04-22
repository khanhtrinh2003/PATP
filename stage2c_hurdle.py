"""Stage 2C: Hurdle (Zero-Modified Poisson) two-part."""
import os, sys, pickle, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design, fit_hurdle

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
y_tr = freq_train["ClaimNb"].values.astype(int)

t0 = time.time()
hurd = fit_hurdle(y_tr, X_tr, X_tr, offset=off_tr,
                  names_hurdle=names, names_count=names, max_iter=25, tol=1e-5)
print(f"Hurdle AIC={hurd.aic:.1f} llf={hurd.llf:.1f} ({time.time()-t0:.1f}s)")

pd.DataFrame({"term": names, "estimate": hurd.beta_hurdle, "std.error": hurd.se_hurdle}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_hurdle_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": hurd.beta_count, "std.error": hurd.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_count_coefficients.csv"), index=False)

pred_hurd_te = hurd.predict(X_te, X_te, offset_c=off_te)
np.savez(os.path.join(ROOT, "state_hurdle.npz"),
         hurd_hurdle=hurd.beta_hurdle, hurd_count=hurd.beta_count,
         hurd_llf=hurd.llf, hurd_aic=hurd.aic, hurd_bic=hurd.bic,
         pred_hurd_te=pred_hurd_te, names=np.array(names, dtype=object))
print("Stage 2C DONE")
