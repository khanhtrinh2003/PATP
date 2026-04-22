"""Stage 5: ML models (Decision Tree, Random Forest, Poisson GBM, Gamma GBM).

Benchmark vs GLM NegBin × Gamma du Stage 2-3.
Subsample 80K rows train frequency pour runtime raisonnable.
"""
import os, sys, pickle, warnings, time, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design
from ml_utils import DecisionTreeRegressor, RandomForestRegressor, PoissonGBM, GammaGBM

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables")
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(TABLES, exist_ok=True); os.makedirs(FIGURES, exist_ok=True)

with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)

freq_train = st["freq_train"]; freq_test = st["freq_test"]
attri_train = st["attri_train"]; attri_test = st["attri_test"]
ref_levels = st["ref_levels"]; FEATURES = st["features"]

# --- Design matrices fréquence
X_fr_tr, names_fr = build_design(freq_train, FEATURES, ref_levels=ref_levels)
X_fr_te, _         = build_design(freq_test,  FEATURES, ref_levels=ref_levels)
# Drop intercept column (first) for tree models — tree implicitly splits on bias
X_fr_tr = X_fr_tr[:, 1:]; X_fr_te = X_fr_te[:, 1:]
names_fr = names_fr[1:]
exp_tr = freq_train["Exposure"].values
exp_te = freq_test["Exposure"].values
y_fr_tr = freq_train["ClaimNb"].values.astype(float)
y_fr_te = freq_test["ClaimNb"].values.astype(float)

# --- Design matrices sévérité
X_sv_tr, names_sv = build_design(attri_train, FEATURES, ref_levels=ref_levels)
X_sv_te, _         = build_design(attri_test,  FEATURES, ref_levels=ref_levels)
X_sv_tr = X_sv_tr[:, 1:]; X_sv_te = X_sv_te[:, 1:]
y_sv_tr = attri_train["ClaimAmount"].values.astype(float)
y_sv_te = attri_test["ClaimAmount"].values.astype(float)

print(f"Freq: X_tr={X_fr_tr.shape}, X_te={X_fr_te.shape}")
print(f"Sev : X_tr={X_sv_tr.shape}, X_te={X_sv_te.shape}")

# --- Subsample train fréquence pour runtime (conserver 60K)
rng = np.random.default_rng(42)
N_SUB = 60000
idx_sub = rng.choice(len(X_fr_tr), size=min(N_SUB, len(X_fr_tr)), replace=False)
X_sub = X_fr_tr[idx_sub]; y_sub = y_fr_tr[idx_sub]; exp_sub = exp_tr[idx_sub]
print(f"Freq subsample for ML: {N_SUB:,} rows (from {len(X_fr_tr):,})")


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def mae(a, b): return float(np.mean(np.abs(a - b)))

results = []

# =====================================================================
# MODELE 1 — Decision Tree (single, for interpretability comparison)
# =====================================================================
t0 = time.time()
dt = DecisionTreeRegressor(max_depth=5, min_leaf_weight=500.0)
# Fit sur taux annualisé y/exposure pondéré par exposure
rate_sub = y_sub / np.clip(exp_sub, 1e-6, None)
dt.fit(X_sub, rate_sub, w=exp_sub)
pred_rate_te_dt = dt.predict(X_fr_te)
pred_count_te_dt = pred_rate_te_dt * exp_te
sp_dt = y_fr_te.sum() / max(pred_count_te_dt.sum(), 1e-6)
results.append({"model":"DecisionTree(d=5)","task":"frequency",
                "RMSE":rmse(y_fr_te, pred_count_te_dt), "MAE":mae(y_fr_te, pred_count_te_dt),
                "SP":sp_dt, "runtime_s":time.time()-t0})
print(f"[DT]        SP={sp_dt:.3f} RMSE={rmse(y_fr_te, pred_count_te_dt):.4f} ({time.time()-t0:.1f}s)")

# =====================================================================
# MODELE 2 — Random Forest (rate, weighted)
# =====================================================================
t0 = time.time()
rf = RandomForestRegressor(n_estimators=20, max_depth=6, min_leaf_weight=200.0,
                           max_features=8, subsample=0.7, seed=2026)
rf.fit(X_sub, rate_sub, w=exp_sub)
pred_rate_te_rf = rf.predict(X_fr_te)
pred_count_te_rf = pred_rate_te_rf * exp_te
sp_rf = y_fr_te.sum() / max(pred_count_te_rf.sum(), 1e-6)
results.append({"model":"RandomForest(20t,d=6)","task":"frequency",
                "RMSE":rmse(y_fr_te, pred_count_te_rf), "MAE":mae(y_fr_te, pred_count_te_rf),
                "SP":sp_rf, "runtime_s":time.time()-t0})
print(f"[RF]        SP={sp_rf:.3f} RMSE={rmse(y_fr_te, pred_count_te_rf):.4f} ({time.time()-t0:.1f}s)")

# =====================================================================
# MODELE 3 — Poisson GBM (real gradient boosting with Poisson loss)
# =====================================================================
t0 = time.time()
pgbm = PoissonGBM(n_estimators=40, max_depth=4, learning_rate=0.15,
                  min_leaf_weight=300.0, max_features=8, subsample=0.8, seed=2026)
pgbm.fit(X_sub, y_sub, exp_sub)
pred_count_te_pgbm = pgbm.predict_count(X_fr_te, exp_te)
sp_pgbm = y_fr_te.sum() / max(pred_count_te_pgbm.sum(), 1e-6)
results.append({"model":"PoissonGBM(40t,d=4,lr=0.15)","task":"frequency",
                "RMSE":rmse(y_fr_te, pred_count_te_pgbm), "MAE":mae(y_fr_te, pred_count_te_pgbm),
                "SP":sp_pgbm, "runtime_s":time.time()-t0})
print(f"[P-GBM]     SP={sp_pgbm:.3f} RMSE={rmse(y_fr_te, pred_count_te_pgbm):.4f} ({time.time()-t0:.1f}s)")

# Save Poisson GBM rate predictions for pure premium integration
pred_rate_te_pgbm = pgbm.predict_rate(X_fr_te)  # annualized freq

# =====================================================================
# MODELE 4 — Gamma GBM sur sévérité attritionnelle
# =====================================================================
t0 = time.time()
gg = GammaGBM(n_estimators=30, max_depth=4, learning_rate=0.12,
              min_leaf_weight=50.0, max_features=8, subsample=0.8, seed=2026)
gg.fit(X_sv_tr, y_sv_tr)
pred_sv_te_gg = gg.predict(X_sv_te)
sp_gg = y_sv_te.mean() / max(pred_sv_te_gg.mean(), 1e-6)
results.append({"model":"GammaGBM(30t,d=4)","task":"severity",
                "RMSE":rmse(y_sv_te, pred_sv_te_gg), "MAE":mae(y_sv_te, pred_sv_te_gg),
                "SP":sp_gg, "runtime_s":time.time()-t0})
print(f"[Gamma-GBM] SP={sp_gg:.3f} RMSE={rmse(y_sv_te, pred_sv_te_gg):.2f} ({time.time()-t0:.1f}s)")

# =====================================================================
# MODELE 5 — Random Forest Severity
# =====================================================================
t0 = time.time()
rf_s = RandomForestRegressor(n_estimators=20, max_depth=6, min_leaf_weight=50.0,
                             max_features=8, subsample=0.7, seed=2026)
rf_s.fit(X_sv_tr, y_sv_tr)
pred_sv_te_rfs = rf_s.predict(X_sv_te)
sp_rfs = y_sv_te.mean() / max(pred_sv_te_rfs.mean(), 1e-6)
results.append({"model":"RandomForestSev(20t,d=6)","task":"severity",
                "RMSE":rmse(y_sv_te, pred_sv_te_rfs), "MAE":mae(y_sv_te, pred_sv_te_rfs),
                "SP":sp_rfs, "runtime_s":time.time()-t0})
print(f"[RF-sev]    SP={sp_rfs:.3f} RMSE={rmse(y_sv_te, pred_sv_te_rfs):.2f} ({time.time()-t0:.1f}s)")

# =====================================================================
# GLM baseline for comparison (load from state_pois_nb.npz + state_sev.npz)
# =====================================================================
pn = np.load(os.path.join(ROOT, "state_pois_nb.npz"), allow_pickle=True)
sv = np.load(os.path.join(ROOT, "state_sev.npz"), allow_pickle=True)
pred_count_te_nb = pn["pred_nb_te"]
pred_sv_te_gm = sv["pred_gm_te"]

sp_nb = y_fr_te.sum() / pred_count_te_nb.sum()
results.append({"model":"GLM NegBin (baseline)","task":"frequency",
                "RMSE":rmse(y_fr_te, pred_count_te_nb), "MAE":mae(y_fr_te, pred_count_te_nb),
                "SP":sp_nb, "runtime_s":35.6})
sp_gm = y_sv_te.mean() / pred_sv_te_gm.mean()
results.append({"model":"GLM Gamma (baseline)","task":"severity",
                "RMSE":rmse(y_sv_te, pred_sv_te_gm), "MAE":mae(y_sv_te, pred_sv_te_gm),
                "SP":sp_gm, "runtime_s":2.7})

# =====================================================================
# Save comparison
# =====================================================================
df = pd.DataFrame(results)
df = df.sort_values(["task","RMSE"]).reset_index(drop=True)
df.to_csv(os.path.join(TABLES, "tp2_ml_comparison.csv"), index=False)
print("\n=== ML vs GLM Comparison ===")
print(df.round(4).to_string(index=False))

# =====================================================================
# Pure premium with ML
# =====================================================================
surprime_cat = 46.62
# PoissonGBM × GammaGBM pure premium
X_sv_all_te, _ = build_design(freq_test, FEATURES, ref_levels=ref_levels)
X_sv_all_te = X_sv_all_te[:, 1:]
pred_sv_all = gg.predict(X_sv_all_te)
prime_ml = pred_rate_te_pgbm * pred_sv_all + surprime_cat
prime_ml_annual = prime_ml.mean()

# GLM NegBin×Gamma reference
from glm_utils import build_design as bd_ref
X_fr_te_full, _ = bd_ref(freq_test, FEATURES, ref_levels=ref_levels)
# Use stored predictions for consistency
pred_rate_nb = pred_count_te_nb / np.clip(exp_te, 1e-6, None)
# Need severity predictions on all test policies (not just attri_test)
# For consistency with stage 4: severity model is applied on full test set
# We can just use the GammaGBM pred_sv_all vs GLM gamma pred on all test policies
# → load from stage4 combination file
combos = pd.read_csv(os.path.join(TABLES, "tp2_pure_premium_combinations.csv"))
prime_glm = combos[(combos["freq_model"]=="NegBin") & (combos["sev_model"]=="Gamma")]["mean_pure_premium_annualized_EUR"].values[0]

summary = pd.DataFrame([
    {"approach":"GLM NegBin × Gamma (retenu)","prime_pure_annual_EUR":round(prime_glm,2),
     "note":"Interpretable, #params=53, auditable ACPR"},
    {"approach":"PoissonGBM × GammaGBM","prime_pure_annual_EUR":round(prime_ml_annual,2),
     "note":"Non-parametric, captures interactions, black-box"},
])
summary.to_csv(os.path.join(TABLES, "tp2_ml_vs_glm_prime.csv"), index=False)
print("\n=== Prime pure ML vs GLM ===")
print(summary.to_string(index=False))

# Save ML state
np.savez(os.path.join(ROOT, "state_ml.npz"),
         pred_rate_te_pgbm=pred_rate_te_pgbm,
         pred_count_te_rf=pred_count_te_rf,
         pred_count_te_pgbm=pred_count_te_pgbm,
         pred_sv_te_gg=pred_sv_te_gg,
         pred_sv_te_rfs=pred_sv_te_rfs,
         prime_ml=prime_ml)
print("\nStage 5 ML DONE")
