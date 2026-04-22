"""Stage 3: Sévérité attritionnelle - Gamma, InvGauss, Lognormal."""
import os, sys, pickle, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design, fit_gamma, fit_invgauss, fit_lognormal

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables"); FIGURES = os.path.join(ROOT, "figures")
sns.set_theme(style="whitegrid", context="notebook", palette="muted")

with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)
attri_train = st["attri_train"]; attri_test = st["attri_test"]
ref_levels = st["ref_levels"]; FEATURES = st["features"]

X_tr, names = build_design(attri_train, FEATURES, ref_levels=ref_levels)
X_te, _ = build_design(attri_test, FEATURES, ref_levels=ref_levels)
y_tr = attri_train["ClaimAmount"].values.astype(float)
y_te = attri_test["ClaimAmount"].values.astype(float)
print(f"attri_train={X_tr.shape}, attri_test={X_te.shape}")

t0 = time.time()
gm = fit_gamma(y_tr, X_tr, names=names)
print(f"Gamma AIC={gm.aic:.1f} disp={gm.dispersion:.4f} ({time.time()-t0:.1f}s)")

t0 = time.time()
ig = fit_invgauss(y_tr, X_tr, names=names)
print(f"InvGauss AIC={ig.aic:.1f} disp={ig.dispersion:.6f} ({time.time()-t0:.1f}s)")

t0 = time.time()
ln = fit_lognormal(y_tr, X_tr, names=names)
print(f"Lognormal AIC={ln.aic:.1f} sigma={ln.sigma:.4f} R2={ln.r2:.4f} ({time.time()-t0:.1f}s)")

for name, mod in [("gamma", gm), ("invgauss", ig), ("lognormal", ln)]:
    if hasattr(mod, "coef_"):
        pd.DataFrame({"term": names, "estimate": mod.coef_, "std.error": mod.se_}).to_csv(
            os.path.join(TABLES, f"tp2_sev_{name}_coefficients.csv"), index=False)

gof_sev = pd.DataFrame([
    {"model":"Gamma","logLik":float(gm.llf),"AIC":float(gm.aic),"BIC":float(gm.bic),
     "deviance":float(gm.deviance),"dispersion":float(gm.dispersion),"R2":np.nan},
    {"model":"InvGauss","logLik":float(ig.llf),"AIC":float(ig.aic),"BIC":float(ig.bic),
     "deviance":float(ig.deviance),"dispersion":float(ig.dispersion),"R2":np.nan},
    {"model":"Lognormal","logLik":float(ln.llf),"AIC":float(ln.aic),"BIC":float(ln.bic),
     "deviance":np.nan,"dispersion":float(ln.sigma**2),"R2":float(ln.r2)},
])
gof_sev.to_csv(os.path.join(TABLES, "tp2_sev_gof.csv"), index=False)
print(gof_sev.round(2).to_string(index=False))

pred_gm = gm.predict(X_te)
pred_ig = ig.predict(X_te)
pred_ln = ln.predict(X_te)

def _rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
def _mae(a,b): return float(np.mean(np.abs(a-b)))

metrics = pd.DataFrame([
    ("Gamma", _rmse(y_te, pred_gm), _mae(y_te, pred_gm), pred_gm.mean(), y_te.mean()),
    ("InvGauss", _rmse(y_te, pred_ig), _mae(y_te, pred_ig), pred_ig.mean(), y_te.mean()),
    ("Lognormal", _rmse(y_te, pred_ln), _mae(y_te, pred_ln), pred_ln.mean(), y_te.mean()),
], columns=["model","RMSE","MAE","predicted_mean","observed_mean"])
metrics["SP_ratio"] = metrics["observed_mean"] / metrics["predicted_mean"]
metrics.to_csv(os.path.join(TABLES, "tp2_sev_test_metrics.csv"), index=False)
print(metrics.round(2).to_string(index=False))

# QQ plots (log scale)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (m, pred) in zip(axes, [("Gamma", pred_gm), ("InvGauss", pred_ig), ("Lognormal", pred_ln)]):
    a = np.sort(np.log(np.clip(y_te, 1, None)))
    b = np.sort(np.log(np.clip(pred, 1, None)))
    n = min(len(a), len(b))
    ax.plot(a[:n], b[:n], ".", alpha=0.4)
    lo = min(a[:n].min(), b[:n].min()); hi = max(a[:n].max(), b[:n].max())
    ax.plot([lo, hi], [lo, hi], "r--")
    ax.set_title(m); ax.set_xlabel("observé (log)"); ax.set_ylabel("prédit (log)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "tp2_sev_qqplots.png"), dpi=110, bbox_inches="tight")
plt.close()

np.savez(os.path.join(ROOT, "state_sev.npz"),
         gm_coef=gm.coef_, ig_coef=ig.coef_, ln_coef=ln.coef_, ln_sigma=ln.sigma,
         gm_llf=gm.llf, ig_llf=ig.llf, ln_llf=ln.llf,
         gm_aic=gm.aic, ig_aic=ig.aic, ln_aic=ln.aic,
         pred_gm_te=pred_gm, pred_ig_te=pred_ig, pred_ln_te=pred_ln,
         names=np.array(names, dtype=object))
print("Stage 3 DONE")
