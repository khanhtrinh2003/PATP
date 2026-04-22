"""Stage 2B: ZIP model (EM algorithm)."""
import os, sys, pickle, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design, fit_zip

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
zip_m = fit_zip(y_tr, X_tr, X_tr, offset=off_tr,
                names_count=names, names_zero=names, max_iter=18, tol=1e-5)
print(f"ZIP AIC={zip_m.aic:.1f} llf={zip_m.llf:.1f} ({time.time()-t0:.1f}s)")

pd.DataFrame({"term": names, "estimate": zip_m.beta_count, "std.error": zip_m.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_count_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": zip_m.beta_zero, "std.error": zip_m.se_zero}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_zero_coefficients.csv"), index=False)

pred_zip_te = zip_m.predict(X_te, X_te, offset_c=off_te)
np.savez(os.path.join(ROOT, "state_zip.npz"),
         zip_count=zip_m.beta_count, zip_zero=zip_m.beta_zero,
         zip_llf=zip_m.llf, zip_aic=zip_m.aic, zip_bic=zip_m.bic,
         pred_zip_te=pred_zip_te, names=np.array(names, dtype=object))
print("Stage 2B DONE")
