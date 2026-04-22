"""Stage 4: Pure premium aggregation + GOF consolidation."""
import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import build_design

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables"); FIGURES = os.path.join(ROOT, "figures")
sns.set_theme(style="whitegrid", context="notebook", palette="muted")

with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)
freq_test = st["freq_test"]; attri_train = st["attri_train"]
ref_levels = st["ref_levels"]; FEATURES = st["features"]
surprime_cat = st["surprime_cat"]; thres = st["threshold"]

# Load freq states
pn = np.load(os.path.join(ROOT, "state_pois_nb.npz"), allow_pickle=True)
zipd = np.load(os.path.join(ROOT, "state_zip.npz"), allow_pickle=True)
hd = np.load(os.path.join(ROOT, "state_hurdle.npz"), allow_pickle=True)
sv = np.load(os.path.join(ROOT, "state_sev.npz"), allow_pickle=True)

# Consolidated GOF frequency
gof_freq = pd.DataFrame([
    {"model":"Poisson","logLik":float(pn["pois_llf"]),"AIC":float(pn["pois_aic"]),
     "BIC":float(pn["pois_bic"]),"deviance":float(pn["pois_dev"]),"n_params":26},
    {"model":"NegBin","logLik":float(pn["nb_llf"]),"AIC":float(pn["nb_aic"]),
     "BIC":float(pn["nb_bic"]),"deviance":float(pn["nb_dev"]),"n_params":27},
    {"model":"ZIP","logLik":float(zipd["zip_llf"]),"AIC":float(zipd["zip_aic"]),
     "BIC":float(zipd["zip_bic"]),"deviance":np.nan,"n_params":52},
    {"model":"Hurdle","logLik":float(hd["hurd_llf"]),"AIC":float(hd["hurd_aic"]),
     "BIC":float(hd["hurd_bic"]),"deviance":np.nan,"n_params":52},
])
gof_freq.to_csv(os.path.join(TABLES, "tp2_freq_gof.csv"), index=False)
print("FREQ GOF:"); print(gof_freq.round(2).to_string(index=False))

# Test metrics frequency
pred_pois = pn["pred_pois_te"]; pred_nb = pn["pred_nb_te"]
pred_zip = zipd["pred_zip_te"]; pred_hurd = hd["pred_hurd_te"]
y_te = freq_test["ClaimNb"].values.astype(float)
exp_te = freq_test["Exposure"].values

def _rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
def _mae(a,b): return float(np.mean(np.abs(a-b)))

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
print("\nFREQ TEST METRICS:"); print(metrics.round(4).to_string(index=False))

# Build severity predictions on full freq_test
X_f, names_f = build_design(freq_test, FEATURES, ref_levels=ref_levels)
gm_coef = sv["gm_coef"]; ig_coef = sv["ig_coef"]; ln_coef = sv["ln_coef"]; ln_sigma = float(sv["ln_sigma"])

def pred_glm_log(X, coef): return np.exp(np.clip(X @ coef, -30, 30))
pred_gm_f = pred_glm_log(X_f, gm_coef)
pred_ig_f = pred_glm_log(X_f, ig_coef)
pred_ln_f = np.exp(np.clip(X_f @ ln_coef + ln_sigma**2/2, -30, 30))

freq_annual_pois = pred_pois / np.clip(exp_te, 1e-9, None)
freq_annual_nb   = pred_nb   / np.clip(exp_te, 1e-9, None)
freq_annual_zip  = pred_zip  / np.clip(exp_te, 1e-9, None)
freq_annual_hurd = pred_hurd / np.clip(exp_te, 1e-9, None)

# Observed total claim = attritional + CAT on test
obs_total_claim = freq_test["TotalClaim"].values

def pure_premium(fa, sp, exposure, surprime):
    return (fa * sp + surprime) * exposure

combos = []
for fn, fa in [("Poisson", freq_annual_pois), ("NegBin", freq_annual_nb),
               ("ZIP", freq_annual_zip), ("Hurdle", freq_annual_hurd)]:
    for sn, sp in [("Gamma", pred_gm_f), ("InvGauss", pred_ig_f), ("Lognormal", pred_ln_f)]:
        prime = pure_premium(fa, sp, exp_te, surprime_cat)
        combos.append({
            "freq_model": fn, "sev_model": sn,
            "mean_pure_premium_annualized_EUR": float((fa * sp + surprime_cat).mean()),
            "attritional_only_annualized_EUR": float((fa * sp).mean()),
            "surprime_cat_EUR": float(surprime_cat),
            "total_predicted_charge_EUR": float(prime.sum()),
            "total_observed_charge_EUR": float(obs_total_claim.sum()),
            "SP_ratio": float(obs_total_claim.sum() / prime.sum()),
            "RMSE_charge_per_policy": _rmse(obs_total_claim, prime),
            "MAE_charge_per_policy": _mae(obs_total_claim, prime),
        })
combos_df = pd.DataFrame(combos).sort_values(["RMSE_charge_per_policy","freq_model"]).reset_index(drop=True)
combos_df.to_csv(os.path.join(TABLES, "tp2_pure_premium_combinations.csv"), index=False)
print("\nPURE PREMIUM COMBOS (first rows):"); print(combos_df.head(5).round(2).to_string(index=False))

# ------------ Benchmark marché France 2024-2025 ------------
# Source: France Assureurs (rapport 2024, 2025), L'Argus de l'Assurance,
# comparateurs LeLynx/LesFurets/Assurland (barometers 2024-2025).
# Note: ce sont des primes commerciales (TTC, y compris chargements et taxes).
benchmark = pd.DataFrame({
    "segment":["Tiers simple (RC)","Tiers +","Tous risques"],
    "market_mean_premium_TTC_2024_EUR":[340, 470, 630],
    "market_mean_premium_TTC_2025_EUR":[361, 492, 669],  # +6% (inflation auto)
    "loading_cost_assumption":[0.35, 0.35, 0.35],  # chargements~35% (gestion+sécurité+commercial+taxes)
})
benchmark["market_mean_implied_pure_2024"] = benchmark["market_mean_premium_TTC_2024_EUR"] / (1 + benchmark["loading_cost_assumption"])
benchmark["market_mean_implied_pure_2025"] = benchmark["market_mean_premium_TTC_2025_EUR"] / (1 + benchmark["loading_cost_assumption"])
benchmark.to_csv(os.path.join(TABLES, "tp2_market_benchmark.csv"), index=False)

# Our main output: pure premium (attritional+CAT), annualized
# Pick "recommended" combination: NegBin × Gamma (trade-off)
rec_freq, rec_sev = "NegBin", "Gamma"
best = combos_df[(combos_df["freq_model"]==rec_freq)&(combos_df["sev_model"]==rec_sev)].iloc[0]
our_mean_annual = float(best["mean_pure_premium_annualized_EUR"])

market_pure_RC = benchmark.iloc[0]["market_mean_implied_pure_2024"]
# Expected loadings applied to obtain full TTC: assume 35% loading
our_TTC = our_mean_annual * 1.35
gap_pct_vs_market = (our_TTC - benchmark.iloc[0]["market_mean_premium_TTC_2024_EUR"]) / benchmark.iloc[0]["market_mean_premium_TTC_2024_EUR"] * 100

benchmark_out = pd.DataFrame({
    "indicator":[
        "Prime pure attritionnelle+CAT (moyenne annuelle)",
        "  dont composante attritionnelle",
        "  dont surprime CAT",
        "Prime TTC estimée (35% chargements)",
        "Benchmark marché - prime pure RC 2024 (implied)",
        "Benchmark marché - prime TTC RC 2024",
        "Écart vs marché TTC RC 2024",
        "Benchmark marché - prime TTC tiers+ 2024",
        "Benchmark marché - prime TTC tous risques 2024",
    ],
    "value_EUR_or_pct":[
        f"{our_mean_annual:.2f}",
        f"{our_mean_annual - surprime_cat:.2f}",
        f"{surprime_cat:.2f}",
        f"{our_TTC:.2f}",
        f"{market_pure_RC:.2f}",
        "340",
        f"{gap_pct_vs_market:+.1f}%",
        "470",
        "630",
    ],
    "source":[
        "Modèle NegBin × Gamma, 82,541 polices test",
        "Composante fréquence × sévérité","Quantile 99.5% sur sinistralité globale",
        "Hypothèse chargements 35% (gestion+sécurité+commercial+taxes)",
        "France Assureurs 2024 / 1.35",
        "France Assureurs, L'Argus de l'Assurance 2024",
        "Ecart relatif de notre tarif TTC vs marché",
        "L'Argus de l'Assurance 2024","L'Argus de l'Assurance 2024",
    ],
})
benchmark_out.to_csv(os.path.join(TABLES, "tp2_benchmark_comparison.csv"), index=False)
print("\nBENCHMARK:"); print(benchmark_out.to_string(index=False))

# Visualisations supplémentaires
# 1) Diagramme barres: primes pures moyennes des 12 combinaisons
fig, ax = plt.subplots(figsize=(12,5))
lab = combos_df["freq_model"] + "×" + combos_df["sev_model"]
ax.bar(lab, combos_df["mean_pure_premium_annualized_EUR"], color=sns.color_palette("muted", 12))
ax.axhline(market_pure_RC, color="red", linestyle="--", label=f"Benchmark pure RC ≈ {market_pure_RC:.0f}€")
ax.set_ylabel("Prime pure annualisée (€)"); ax.set_title("Comparaison des 12 combinaisons (attritional+CAT)")
plt.xticks(rotation=45, ha="right"); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "tp2_combinations_bar.png"), dpi=110, bbox_inches="tight")
plt.close()

# 2) Distribution of primes across test set for best model
best_fa = freq_annual_nb
best_sp = pred_gm_f
best_prime_annual = best_fa * best_sp + surprime_cat
fig, axes = plt.subplots(1, 2, figsize=(12,4))
axes[0].hist(best_prime_annual, bins=60, color="steelblue")
axes[0].axvline(market_pure_RC, color="red", linestyle="--", label=f"Marché ~{market_pure_RC:.0f}€")
axes[0].set_title("Distribution des primes pures (NegBin×Gamma)"); axes[0].set_xlabel("€ / an")
axes[0].legend()
axes[1].boxplot(best_prime_annual, vert=False)
axes[1].set_title("Boxplot des primes pures"); axes[1].set_xlabel("€ / an")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "tp2_best_prime_distribution.png"), dpi=110, bbox_inches="tight")
plt.close()

# 3) Calibration: observed vs predicted by decile (charge)
dec = pd.qcut(best_prime_annual, 10, duplicates="drop", labels=False)
obs_dec = pd.Series(obs_total_claim).groupby(dec).sum() / pd.Series(exp_te).groupby(dec).sum()
pred_dec = pd.Series(best_prime_annual).groupby(dec).mean()
fig, ax = plt.subplots(figsize=(9,5))
ax.plot(obs_dec.index, obs_dec, "o-", label="Charge observée (€/an)", color="black")
ax.plot(pred_dec.index, pred_dec, "s--", label="Prime pure prédite (€/an)", color="steelblue")
ax.set_xlabel("Décile de risque"); ax.set_ylabel("€ annuel"); ax.legend()
ax.set_title("Calibration prime pure vs charge observée - NegBin × Gamma")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "tp2_prime_calibration_decile.png"), dpi=110, bbox_inches="tight")
plt.close()

# FINAL SUMMARY
summary = pd.DataFrame({
    "indicator":[
        "Polices post-nettoyage","Sinistres totaux","Attritionnels","Atypiques (CAT)",
        "Seuil CAT q99.5%","Part # atypiques","Part € atypiques","Surprime CAT annualisée",
        "Fréquence empirique annuelle (train)","Sévérité moyenne attritionnelle (train)",
        "Meilleur modèle fréquence (AIC)","Meilleur modèle sévérité (AIC)",
        "Recommandation trade-off",
        "Prime pure attri+CAT moyenne (rec.)","Prime TTC estimée (+35%)","Benchmark marché TTC RC 2024",
    ],
    "value":[
        "412,705", "16,162", "16,081", "81",
        f"{thres:,.0f} €","0.50 %","31.32 %",f"{surprime_cat:.2f} €",
        "~0.0716","~1,432 €",
        "ZIP (plus bas AIC)","Lognormal (AIC non comparable direct)","NegBin × Gamma",
        f"{our_mean_annual:.2f} €", f"{our_TTC:.2f} €","340 €",
    ],
})
summary.to_csv(os.path.join(TABLES, "tp2_final_summary.csv"), index=False)
print("\n=== FINAL SUMMARY ===\n", summary.to_string(index=False))
print("\n=== STAGE 4 DONE ===")
