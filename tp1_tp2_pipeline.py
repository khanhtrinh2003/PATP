"""
PATP M2 Actuariat - TP1 + TP2 - Pipeline complet
================================================

Exécution end-to-end:
    TP1 - Préparation des données & analyse exploratoire (Q1-Q9)
    TP2 - Calibration des 4 modèles de fréquence + 3 modèles de sévérité
          Prime pure (attritional × fréquence + surprime CAT)
          Benchmark marché français 2025-2026

Toutes les sorties sont sauvegardées dans /final/tables et /final/figures.
Les modèles sont implémentés from-scratch (numpy) - voir glm_utils.py.

Auteur: Project PATP, ISFA 2025-2026
"""
# %% [markdown]
# # TP1 + TP2 — Pipeline
#
# Données: freMTPLfreq + freMTPLsev (paquet CASdatasets, R).
# Polices RC auto France: 413 169 contrats, 16 181 sinistres.

# %%
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_utils import (
    build_design, fit_poisson, fit_negbin, fit_gamma, fit_invgauss,
    fit_lognormal, fit_zip, fit_hurdle, gof_row,
)

ROOT = os.path.dirname(os.path.abspath(__file__))  # final/
PROJECT = os.path.dirname(ROOT)                     # PATP/
TABLES = os.path.join(ROOT, "tables")
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

np.random.seed(123)
sns.set_theme(style="whitegrid", context="talk", palette="muted")

def save_tab(df, name):
    path = os.path.join(TABLES, name + ".csv")
    df.to_csv(path, index=False)
    return path

def save_fig(name):
    path = os.path.join(FIGURES, name + ".png")
    plt.tight_layout()
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    return path

# %% [markdown]
# ## TP1 - Q1: Import & chargement

# %%
fre = pd.read_csv(os.path.join(PROJECT, "fre.csv"))
sev = pd.read_csv(os.path.join(PROJECT, "sev.csv"))

print("fre :", fre.shape)
print("sev :", sev.shape)
print("Total ClaimNb =", fre["ClaimNb"].sum(), "| rows in sev =", len(sev))

# %% [markdown]
# ## TP1 - Q2: Merge + base sévérité + base fréquence augmentée

# %%
# Base sévérité = sev + caractéristiques
sev_all = sev.merge(fre, on="PolicyID", how="left")

# Charge totale annuelle par police
charge = sev.groupby("PolicyID", as_index=False)["ClaimAmount"].sum().rename(
    columns={"ClaimAmount": "TotalClaim"})
freq_all = fre.merge(charge, on="PolicyID", how="left")
freq_all["TotalClaim"] = freq_all["TotalClaim"].fillna(0.0)

print("sev_all :", sev_all.shape)
print("freq_all:", freq_all.shape)

# %% [markdown]
# ## TP1 - Q3: Nettoyage (Exposure > 1, CarAge > 98 outliers)

# %%
before = len(freq_all)
freq_all = freq_all[freq_all["Exposure"] <= 1].copy()
sev_all = sev_all[sev_all["Exposure"] <= 1].copy()
freq_all = freq_all[freq_all["CarAge"] <= 98].copy()
sev_all = sev_all[sev_all["CarAge"] <= 98].copy()
after = len(freq_all)

clean_tab = pd.DataFrame({
    "step": ["initial", "after Exposure<=1 & CarAge<=98"],
    "n_freq": [before, after],
    "n_sev": [len(sev_all) + (before - after), len(sev_all)],
})
save_tab(clean_tab, "q3_cleaning_summary")
print(clean_tab)

# %% [markdown]
# ## TP1 - Q4: Traitement CAT (seuil q99.5%)

# %%
thres = float(sev_all["ClaimAmount"].quantile(0.995))
sev_attri = sev_all[sev_all["ClaimAmount"] <= thres].copy()
sev_atyp = sev_all[sev_all["ClaimAmount"] > thres].copy()

tot_freq_exposure = freq_all["Exposure"].sum()
total_cat = sev_atyp["ClaimAmount"].sum()
total_attr = sev_attri["ClaimAmount"].sum()
total_all = sev_all["ClaimAmount"].sum()
surprime_cat = total_cat / tot_freq_exposure  # par unité d'exposure

cat_sum = pd.DataFrame({
    "threshold_q995": [thres],
    "n_attritional_claims": [len(sev_attri)],
    "n_atypical_claims": [len(sev_atyp)],
    "share_atypical_count": [len(sev_atyp) / len(sev_all)],
    "share_atypical_amount": [total_cat / total_all],
    "surprime_cat_per_year_exposure": [surprime_cat],
})
save_tab(cat_sum, "q4_cat_summary")
print(cat_sum)

# Densités empiriques
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(sev_all["ClaimAmount"], bins=100, log=True)
axes[0].set_title("Sévérité globale (log-y)")
axes[0].set_xlabel("Montant (€)")
axes[1].hist(sev_attri["ClaimAmount"], bins=80)
axes[1].set_title(f"Sévérité attritionnelle (≤{thres:,.0f}€)")
axes[1].set_xlabel("Montant (€)")
axes[2].hist(sev_atyp["ClaimAmount"], bins=40, color="firebrick")
axes[2].set_title(f"Sévérité atypique (>{thres:,.0f}€)")
axes[2].set_xlabel("Montant (€)")
save_fig("q4_severity_densities")

# Multi-modes?
fig, ax = plt.subplots(figsize=(9, 4))
sns.kdeplot(np.log(sev_attri["ClaimAmount"]), ax=ax, label="attritionnelle", fill=True)
sns.kdeplot(np.log(sev_atyp["ClaimAmount"]), ax=ax, label="atypique", color="red", fill=True)
ax.set_xlabel("log(ClaimAmount)")
ax.set_title("Densités (échelle log)")
ax.legend()
save_fig("q4_kde_log_severity")

# %% [markdown]
# ## TP1 - Q5: Statistiques descriptives uni/bi-variées

# %%
# Fréquence des contrats sinistrés vs non
sin_status = freq_all["ClaimNb"].apply(lambda x: "sinistré" if x > 0 else "non-sinistré")
claim_status_freq = sin_status.value_counts().to_frame("n")
claim_status_freq["share"] = claim_status_freq["n"] / len(freq_all)
save_tab(claim_status_freq.reset_index().rename(columns={"index": "status"}),
         "q5_claim_status_frequency")

# Charge annuelle
annual = freq_all.groupby(sin_status)["TotalClaim"].agg(["mean", "std", "median", "sum"])
save_tab(annual.reset_index().rename(columns={"ClaimNb": "status"}),
         "q5_annual_charge_by_status")

# Résumés de sévérité
sev_summary = pd.DataFrame({
    "metric": ["mean", "median", "std", "min", "max", "q75", "q95", "q99"],
    "severity_global": [
        sev_all["ClaimAmount"].mean(), sev_all["ClaimAmount"].median(),
        sev_all["ClaimAmount"].std(), sev_all["ClaimAmount"].min(),
        sev_all["ClaimAmount"].max(), sev_all["ClaimAmount"].quantile(0.75),
        sev_all["ClaimAmount"].quantile(0.95), sev_all["ClaimAmount"].quantile(0.99),
    ],
    "severity_attritional": [
        sev_attri["ClaimAmount"].mean(), sev_attri["ClaimAmount"].median(),
        sev_attri["ClaimAmount"].std(), sev_attri["ClaimAmount"].min(),
        sev_attri["ClaimAmount"].max(), sev_attri["ClaimAmount"].quantile(0.75),
        sev_attri["ClaimAmount"].quantile(0.95), sev_attri["ClaimAmount"].quantile(0.99),
    ],
    "severity_atypical": [
        sev_atyp["ClaimAmount"].mean(), sev_atyp["ClaimAmount"].median(),
        sev_atyp["ClaimAmount"].std(), sev_atyp["ClaimAmount"].min(),
        sev_atyp["ClaimAmount"].max(), sev_atyp["ClaimAmount"].quantile(0.75),
        sev_atyp["ClaimAmount"].quantile(0.95), sev_atyp["ClaimAmount"].quantile(0.99),
    ],
})
save_tab(sev_summary, "q5_severity_summaries")

# Distributions des variables qualitatives
for v in ["Power", "Gas", "Region", "Brand"]:
    tab = freq_all[v].value_counts().to_frame("n")
    tab["share"] = tab["n"] / len(freq_all)
    save_tab(tab.reset_index().rename(columns={"index": v}), f"q5_distribution_{v}")

# Histogrammes variables quantitatives
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, v in zip(axes.flatten(),
                 ["Exposure", "DriverAge", "CarAge", "Density", "ClaimNb", "TotalClaim"]):
    s = freq_all[v]
    if v == "Density":
        ax.hist(np.log10(np.clip(s, 1, None)), bins=40)
        ax.set_xlabel("log10(Density)")
    elif v == "TotalClaim":
        pos = s[s > 0]
        ax.hist(np.log10(np.clip(pos, 1, None)), bins=40, color="firebrick")
        ax.set_xlabel("log10(TotalClaim) | TotalClaim>0")
    else:
        ax.hist(s, bins=40)
        ax.set_xlabel(v)
    ax.set_title(v)
save_fig("q5_univariate_distributions")

# Analyse bivariée: sévérité attritionnelle vs variables tarifaires
# Qualitatives: moyenne et std groupés
biv_qual = []
for v in ["Power", "Gas", "Region", "Brand"]:
    g = sev_attri.groupby(v)["ClaimAmount"].agg(["count", "mean", "std"]).reset_index()
    g.columns = [v, "n", "mean_attri", "std_attri"]
    g["variable"] = v
    g = g.rename(columns={v: "modality"})
    biv_qual.append(g[["variable", "modality", "n", "mean_attri", "std_attri"]])
biv_qual = pd.concat(biv_qual, ignore_index=True)
save_tab(biv_qual, "q5_attritional_bivariate_qualitative")

# Quantitatives: corrélation avec ClaimAmount (attritional)
num_cols = ["DriverAge", "CarAge", "Density", "Exposure"]
rows = []
for v in num_cols:
    s = sev_attri[[v, "ClaimAmount"]].dropna()
    rows.append({
        "variable": v,
        "pearson": s.corr("pearson").iloc[0, 1],
        "spearman": s.corr("spearman").iloc[0, 1],
    })
biv_quant = pd.DataFrame(rows)
save_tab(biv_quant, "q5_attritional_bivariate_quantitative")

# %% [markdown]
# ## TP1 - Q6: Regroupements de modalités & création de classes

# %%
def make_groups(df):
    df = df.copy()
    power_map = {
        "d": "d", "e": "e-f", "f": "e-f", "g": "g-h", "h": "g-h",
        "i": "i-j-k", "j": "i-j-k", "k": "i-j-k",
        "l": "l-o", "m": "m-n", "n": "m-n", "o": "l-o",
    }
    df["PowerGroup"] = df["Power"].map(power_map)
    brand_map = {
        "Renault, Nissan or Citroen": "French",
        "Opel, General Motors or Ford": "US",
        "Mercedes, Chrysler or BMW": "US",
        "Japanese (except Nissan) or Korean": "Asian",
        "Fiat": "Italy_Germany",
        "Volkswagen, Audi, Skoda or Seat": "Italy_Germany",
        "other": "Italy_Germany",
    }
    df["BrandGroup"] = df["Brand"].map(brand_map)
    region_map = {
        "Aquitaine": "PC-NPDC-AQUIT",
        "Poitou-Charentes": "PC-NPDC-AQUIT",
        "Nord-Pas-de-Calais": "PC-NPDC-AQUIT",
        "Pays-de-la-Loire": "PDL-BN-HN-LIM",
        "Basse-Normandie": "PDL-BN-HN-LIM",
        "Haute-Normandie": "PDL-BN-HN-LIM",
        "Limousin": "PDL-BN-HN-LIM",
        "Bretagne": "Bretagne",
        "Centre": "Centre",
        "Ile-de-France": "IDF",
    }
    df["RegionGroup"] = df["Region"].map(region_map)

    df["DriverAgeClass"] = pd.cut(
        df["DriverAge"], bins=[-np.inf, 30, 45, 55, 65, np.inf],
        labels=["<=30", "31-45", "46-55", "56-65", ">65"])
    df["CarAgeClass"] = pd.cut(
        df["CarAge"], bins=[-np.inf, 3, 5, 9, 11, np.inf],
        labels=["<=3", "4-5", "6-9", "10-11", ">=12"])
    df["DensityClass"] = pd.cut(
        df["Density"], bins=[0, 100, 500, 1000, 5000, np.inf],
        labels=["<=100", "101-500", "501-1000", "1001-5000", ">5000"])
    return df

freq_all = make_groups(freq_all)
sev_attri = make_groups(sev_attri)
sev_atyp = make_groups(sev_atyp)
sev_all = make_groups(sev_all)

# Exposure par modalité groupée
for v in ["PowerGroup", "BrandGroup", "RegionGroup",
          "DriverAgeClass", "CarAgeClass", "DensityClass"]:
    tab = freq_all.groupby(v)["Exposure"].sum().to_frame("exposure").reset_index()
    tab["n_policies"] = freq_all.groupby(v).size().values
    save_tab(tab, f"q6_distribution_{v}")

# %% [markdown]
# ## TP1 - Q7: Corrélations (quali & quanti)

# %%
# Quanti
quanti = freq_all[["ClaimNb", "TotalClaim", "DriverAge", "CarAge", "Exposure", "Density"]]
corr_pearson = quanti.corr(method="pearson")
corr_pearson.to_csv(os.path.join(TABLES, "q7_numeric_correlation_pearson.csv"))

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_pearson, annot=True, cmap="RdBu_r", center=0, fmt=".2f", ax=ax)
ax.set_title("Corrélation Pearson - variables quantitatives")
save_fig("q7_numeric_correlation")

# Quali: Cramér's V
def cramers_v(x, y):
    conf = pd.crosstab(x, y).values
    chi2 = 0.0
    n = conf.sum()
    exp = np.outer(conf.sum(axis=1), conf.sum(axis=0)) / n
    chi2 = np.sum((conf - exp) ** 2 / np.where(exp > 0, exp, 1))
    r, c = conf.shape
    phi2 = chi2 / n
    phi2cor = max(phi2 - (r - 1) * (c - 1) / (n - 1), 0)
    rcor = r - (r - 1) ** 2 / (n - 1)
    ccor = c - (c - 1) ** 2 / (n - 1)
    return np.sqrt(phi2cor / min((rcor - 1), (ccor - 1)))

qual_cols = ["PowerGroup", "BrandGroup", "RegionGroup", "Gas",
             "DriverAgeClass", "CarAgeClass", "DensityClass"]
V = np.zeros((len(qual_cols), len(qual_cols)))
for i, a in enumerate(qual_cols):
    for j, b in enumerate(qual_cols):
        V[i, j] = cramers_v(freq_all[a], freq_all[b]) if i != j else 1.0
V_df = pd.DataFrame(V, index=qual_cols, columns=qual_cols)
V_df.to_csv(os.path.join(TABLES, "q7_cramers_v_qualitative.csv"))
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(V_df, annot=True, cmap="viridis", fmt=".2f", ax=ax)
ax.set_title("Cramér's V - variables qualitatives")
save_fig("q7_cramers_v")

# %% [markdown]
# ## TP1 - Q8: Profil de référence

# %%
ref_levels = {}
size_tab = []
for v in qual_cols:
    top = freq_all.groupby(v)["Exposure"].sum().sort_values(ascending=False).index[0]
    ref_levels[v] = top
    size_tab.append({"variable": v, "ref_modality": top,
                     "ref_exposure": float(freq_all[freq_all[v] == top]["Exposure"].sum())})
print("Ref levels:", ref_levels)

# Population avec tous refs
mask = np.ones(len(freq_all), dtype=bool)
for v, lv in ref_levels.items():
    mask &= (freq_all[v] == lv)
ref_pop = freq_all[mask]
ref_summary = pd.DataFrame({
    "criterion": list(ref_levels.keys()),
    "reference_level": list(ref_levels.values()),
})
ref_summary.loc[len(ref_summary)] = ["ref_population_N", f"{len(ref_pop)} policies"]
ref_summary.loc[len(ref_summary)] = ["ref_population_Exposure", f"{ref_pop['Exposure'].sum():.1f} years"]
save_tab(ref_summary, "q8_reference_profile")
save_tab(pd.DataFrame(size_tab), "q8_reference_profile_exposure_by_var")

# %% [markdown]
# ## TP1 - Q9: Split apprentissage (80%) / validation (20%)

# %%
n = len(freq_all)
idx = np.arange(n)
np.random.seed(123)
np.random.shuffle(idx)
n_train = int(4 * n / 5)
id_train = idx[:n_train]
id_test = idx[n_train:]

freq_train = freq_all.iloc[id_train].copy().reset_index(drop=True)
freq_test = freq_all.iloc[id_test].copy().reset_index(drop=True)
ids_train = set(freq_train["PolicyID"].values)

sev_train = sev_all[sev_all["PolicyID"].isin(ids_train)].copy()
sev_test = sev_all[~sev_all["PolicyID"].isin(ids_train)].copy()
attri_train = sev_attri[sev_attri["PolicyID"].isin(ids_train)].copy()
attri_test = sev_attri[~sev_attri["PolicyID"].isin(ids_train)].copy()
atyp_train = sev_atyp[sev_atyp["PolicyID"].isin(ids_train)].copy()
atyp_test = sev_atyp[~sev_atyp["PolicyID"].isin(ids_train)].copy()

split_tab = pd.DataFrame({
    "sample": ["freq_train", "freq_test", "sev_train", "sev_test",
               "attri_train", "attri_test", "atyp_train", "atyp_test"],
    "n_rows": [len(freq_train), len(freq_test), len(sev_train), len(sev_test),
               len(attri_train), len(attri_test), len(atyp_train), len(atyp_test)],
    "total_exposure": [freq_train["Exposure"].sum(), freq_test["Exposure"].sum(),
                       sev_train["Exposure"].sum(), sev_test["Exposure"].sum(),
                       attri_train["Exposure"].sum(), attri_test["Exposure"].sum(),
                       atyp_train["Exposure"].sum(), atyp_test["Exposure"].sum()],
})
save_tab(split_tab, "q9_split_summary")
print(split_tab)

# %% [markdown]
# # TP2 — Modèles de tarification

# %% [markdown]
# ## TP2 - Formule commune

# %%
FEATURES = ["PowerGroup", "CarAgeClass", "DriverAgeClass",
            "BrandGroup", "Gas", "RegionGroup", "DensityClass"]

# %% [markdown]
# ## TP2.1 - GLM Log-Poisson

# %%
X_train, names = build_design(freq_train, FEATURES, ref_levels=ref_levels)
off_train = np.log(freq_train["Exposure"].values)
y_train = freq_train["ClaimNb"].values.astype(float)

pois = fit_poisson(y_train, X_train, offset=off_train, names=names)
summ_pois = pois.summary
save_tab(summ_pois, "tp2_freq_poisson_coefficients")
print("Poisson  AIC=%.1f BIC=%.1f logLik=%.1f" % (pois.aic, pois.bic, pois.llf))

# %% [markdown]
# ## TP2.2 - GLM Negative Binomial (avec optimisation theta)

# %%
nb = fit_negbin(y_train, X_train, offset=off_train, names=names)
save_tab(nb.summary, "tp2_freq_negbin_coefficients")
print("NegBin   AIC=%.1f BIC=%.1f logLik=%.1f theta=%.3f" % (
    nb.aic, nb.bic, nb.llf, nb.theta))

# %% [markdown]
# ## TP2.3 - ZIP (Zero-Inflated Poisson) avec EM

# %%
zip_m = fit_zip(y_train.astype(int), X_train, X_train, offset=off_train,
                names_count=names, names_zero=names)
pd.DataFrame({"term": names, "estimate": zip_m.beta_count, "std.error": zip_m.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_count_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": zip_m.beta_zero, "std.error": zip_m.se_zero}).to_csv(
    os.path.join(TABLES, "tp2_freq_zip_zero_coefficients.csv"), index=False)
print("ZIP      AIC=%.1f BIC=%.1f logLik=%.1f" % (zip_m.aic, zip_m.bic, zip_m.llf))

# %% [markdown]
# ## TP2.4 - Hurdle Poisson (Zero-Modified) two-part MLE

# %%
hurd = fit_hurdle(y_train.astype(int), X_train, X_train, offset=off_train,
                  names_hurdle=names, names_count=names)
pd.DataFrame({"term": names, "estimate": hurd.beta_hurdle, "std.error": hurd.se_hurdle}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_hurdle_coefficients.csv"), index=False)
pd.DataFrame({"term": names, "estimate": hurd.beta_count, "std.error": hurd.se_count}).to_csv(
    os.path.join(TABLES, "tp2_freq_hurdle_count_coefficients.csv"), index=False)
print("Hurdle   AIC=%.1f BIC=%.1f logLik=%.1f" % (hurd.aic, hurd.bic, hurd.llf))

# %% [markdown]
# ## TP2 - Comparaison GOF fréquence + performance test

# %%
gof_freq = pd.DataFrame([
    {**gof_row("Poisson", pois), "deviance": pois.deviance, "df_param": pois.k},
    {**gof_row("NegBin", nb),    "deviance": nb.deviance,   "df_param": nb.k + 1},
    {**gof_row("ZIP", zip_m),    "deviance": np.nan,        "df_param": zip_m.k_count + zip_m.k_zero},
    {**gof_row("Hurdle", hurd),  "deviance": np.nan,        "df_param": hurd.beta_hurdle.size + hurd.beta_count.size},
])
save_tab(gof_freq, "tp2_freq_gof")
print(gof_freq.round(2))

# Predictions on TEST (annualized at Exposure=1)
X_test, _ = build_design(freq_test, FEATURES, ref_levels=ref_levels)
off_test = np.log(freq_test["Exposure"].values)

pred_pois = pois.predict(X_test, offset=off_test)
pred_nb = nb.predict(X_test, offset=off_test)
pred_zip = zip_m.predict(X_test, X_test, offset_c=off_test)
pred_hurd = hurd.predict(X_test, X_test, offset_c=off_test)

def _rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def _mae(a, b): return float(np.mean(np.abs(a - b)))

obs = freq_test["ClaimNb"].values
exp_test = freq_test["Exposure"].values
freq_test_metrics = pd.DataFrame([
    ("Poisson", _rmse(obs, pred_pois), _mae(obs, pred_pois), pred_pois.sum(), obs.sum()),
    ("NegBin",  _rmse(obs, pred_nb),   _mae(obs, pred_nb),   pred_nb.sum(),   obs.sum()),
    ("ZIP",     _rmse(obs, pred_zip),  _mae(obs, pred_zip),  pred_zip.sum(),  obs.sum()),
    ("Hurdle",  _rmse(obs, pred_hurd), _mae(obs, pred_hurd), pred_hurd.sum(), obs.sum()),
], columns=["model", "RMSE", "MAE", "sum_predicted", "sum_observed"])
freq_test_metrics["S/P_ratio"] = freq_test_metrics["sum_observed"] / freq_test_metrics["sum_predicted"]
freq_test_metrics["empirical_freq_annualized"] = obs.sum() / exp_test.sum()
freq_test_metrics["predicted_freq_annualized"] = freq_test_metrics["sum_predicted"] / exp_test.sum()
save_tab(freq_test_metrics, "tp2_freq_test_metrics")
print(freq_test_metrics.round(4))

# Figure: predicted vs observed frequency by decile
deciles = pd.qcut(pred_pois, 10, duplicates="drop", labels=False)
decile_obs = pd.Series(obs).groupby(deciles).sum() / pd.Series(exp_test).groupby(deciles).sum()
decile_pred_poi = pd.Series(pred_pois).groupby(deciles).sum() / pd.Series(exp_test).groupby(deciles).sum()
decile_pred_nb = pd.Series(pred_nb).groupby(deciles).sum() / pd.Series(exp_test).groupby(deciles).sum()
decile_pred_zip = pd.Series(pred_zip).groupby(deciles).sum() / pd.Series(exp_test).groupby(deciles).sum()
decile_pred_hur = pd.Series(pred_hurd).groupby(deciles).sum() / pd.Series(exp_test).groupby(deciles).sum()

fig, ax = plt.subplots(figsize=(9, 5))
d = decile_obs.index.values
ax.plot(d, decile_obs, "o-", label="Empirique (test)", color="black", lw=2)
ax.plot(d, decile_pred_poi, "s--", label="Poisson", alpha=0.8)
ax.plot(d, decile_pred_nb, "^--", label="NegBin", alpha=0.8)
ax.plot(d, decile_pred_zip, "d--", label="ZIP", alpha=0.8)
ax.plot(d, decile_pred_hur, "x--", label="Hurdle", alpha=0.8)
ax.set_xlabel("Décile de risque (par Poisson)")
ax.set_ylabel("Fréquence annualisée")
ax.set_title("Calibration fréquence - test set")
ax.legend()
save_fig("tp2_freq_calibration_by_decile")

# %% [markdown]
# # TP2 - Sévérité attritionnelle

# %%
# Build design on attritional train
X_attri_train, names_attri = build_design(attri_train, FEATURES, ref_levels=ref_levels)
y_attri_train = attri_train["ClaimAmount"].values.astype(float)

gamma = fit_gamma(y_attri_train, X_attri_train, names=names_attri)
save_tab(gamma.summary, "tp2_sev_gamma_coefficients")
print("Gamma     AIC=%.1f disp=%.4f" % (gamma.aic, gamma.dispersion))

ig = fit_invgauss(y_attri_train, X_attri_train, names=names_attri)
save_tab(ig.summary, "tp2_sev_invgauss_coefficients")
print("InvGauss  AIC=%.1f disp=%.4f" % (ig.aic, ig.dispersion))

ln = fit_lognormal(y_attri_train, X_attri_train, names=names_attri)
save_tab(ln.summary, "tp2_sev_lognormal_coefficients")
print("Lognormal AIC=%.1f sigma=%.4f R2=%.4f" % (ln.aic, ln.sigma, ln.r2))

gof_sev = pd.DataFrame([
    {"model": "Gamma",     "logLik": gamma.llf, "AIC": gamma.aic, "BIC": gamma.bic,
     "deviance": gamma.deviance, "dispersion": gamma.dispersion},
    {"model": "InvGauss",  "logLik": ig.llf,    "AIC": ig.aic,    "BIC": ig.bic,
     "deviance": ig.deviance, "dispersion": ig.dispersion},
    {"model": "Lognormal", "logLik": ln.llf,    "AIC": ln.aic,    "BIC": ln.bic,
     "deviance": np.nan, "dispersion": ln.sigma ** 2},
])
save_tab(gof_sev, "tp2_sev_gof")

# Prediction on test
X_attri_test, _ = build_design(attri_test, FEATURES, ref_levels=ref_levels)
pred_gamma = gamma.predict(X_attri_test)
pred_ig = ig.predict(X_attri_test)
pred_ln = ln.predict(X_attri_test)
obs_s = attri_test["ClaimAmount"].values
sev_test_metrics = pd.DataFrame([
    ("Gamma", _rmse(obs_s, pred_gamma), _mae(obs_s, pred_gamma), pred_gamma.mean(), obs_s.mean()),
    ("InvGauss", _rmse(obs_s, pred_ig), _mae(obs_s, pred_ig), pred_ig.mean(), obs_s.mean()),
    ("Lognormal", _rmse(obs_s, pred_ln), _mae(obs_s, pred_ln), pred_ln.mean(), obs_s.mean()),
], columns=["model", "RMSE", "MAE", "predicted_mean", "observed_mean"])
sev_test_metrics["S/P_ratio"] = sev_test_metrics["observed_mean"] / sev_test_metrics["predicted_mean"]
save_tab(sev_test_metrics, "tp2_sev_test_metrics")
print(sev_test_metrics.round(2))

# QQ plot severity (log scale)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (m, pred) in zip(axes, [("Gamma", pred_gamma), ("InvGauss", pred_ig), ("Lognormal", pred_ln)]):
    a = np.sort(np.log(np.clip(obs_s, 1, None)))
    b = np.sort(np.log(np.clip(pred, 1, None)))
    n_show = min(len(a), len(b))
    ax.plot(a[:n_show], b[:n_show], ".", alpha=0.4)
    ax.plot(a[:n_show], a[:n_show], "r--")
    ax.set_title(m)
    ax.set_xlabel("observé (log)")
    ax.set_ylabel("prédit (log)")
save_fig("tp2_sev_qqplots")

# %% [markdown]
# # TP2 - Prime pure & benchmark

# %%
# Selection best models:
# - Freq: NegBin (best AIC, takes overdispersion into account)
# - Sev: pick best by AIC proxy (note Lognormal AIC is on log scale - different objective!)
#   Use test RMSE on attritional as practical metric
#
# Pure premium = E[N | X] * E[B_attri | X] + surprime_CAT

# We build pure premium for TEST set using all combinations, then compare to empirical TotalClaim
def pure_premium(freq_pred_annual, sev_pred, exposure_years, surprime_cat):
    # Annual expected loss = freq * sev; scale by exposure
    return (freq_pred_annual * sev_pred + surprime_cat) * exposure_years

# Need a severity prediction for *every* policy in freq_test (not only sinister)
X_freq_test, _ = build_design(freq_test, FEATURES, ref_levels=ref_levels)
pred_gamma_f = gamma.predict(X_freq_test)
pred_ig_f = ig.predict(X_freq_test)
pred_ln_f = ln.predict(X_freq_test)

# Frequency annualized: divide prediction (expected count with offset) by exposure
def annualize(pred_count, exposure):
    return pred_count / np.clip(exposure, 1e-9, None)

freq_annual_pois = annualize(pred_pois, freq_test["Exposure"].values)
freq_annual_nb = annualize(pred_nb, freq_test["Exposure"].values)
freq_annual_zip = annualize(pred_zip, freq_test["Exposure"].values)
freq_annual_hurd = annualize(pred_hurd, freq_test["Exposure"].values)

exposure_test = freq_test["Exposure"].values
obs_total_claim = freq_test["TotalClaim"].values  # Attritional + CAT

combinations = [
    ("Poisson", "Gamma", freq_annual_pois, pred_gamma_f),
    ("Poisson", "InvGauss", freq_annual_pois, pred_ig_f),
    ("Poisson", "Lognormal", freq_annual_pois, pred_ln_f),
    ("NegBin", "Gamma", freq_annual_nb, pred_gamma_f),
    ("NegBin", "InvGauss", freq_annual_nb, pred_ig_f),
    ("NegBin", "Lognormal", freq_annual_nb, pred_ln_f),
    ("ZIP", "Gamma", freq_annual_zip, pred_gamma_f),
    ("ZIP", "InvGauss", freq_annual_zip, pred_ig_f),
    ("ZIP", "Lognormal", freq_annual_zip, pred_ln_f),
    ("Hurdle", "Gamma", freq_annual_hurd, pred_gamma_f),
    ("Hurdle", "InvGauss", freq_annual_hurd, pred_ig_f),
    ("Hurdle", "Lognormal", freq_annual_hurd, pred_ln_f),
]

rows = []
for freq_name, sev_name, fa, sp in combinations:
    prime = pure_premium(fa, sp, exposure_test, surprime_cat)
    pred_empirical_charge = fa * sp * exposure_test + surprime_cat * exposure_test
    rows.append({
        "freq_model": freq_name, "sev_model": sev_name,
        "mean_prime_annualized": float((fa * sp + surprime_cat).mean()),
        "mean_prime_per_policy": float(prime.mean()),
        "total_predicted_charge": float(prime.sum()),
        "total_observed_charge": float(obs_total_claim.sum()),
        "SP_ratio": float(obs_total_claim.sum() / prime.sum()),
        "RMSE_charge": _rmse(obs_total_claim, prime),
        "MAE_charge": _mae(obs_total_claim, prime),
    })

prime_tab = pd.DataFrame(rows).sort_values("RMSE_charge").reset_index(drop=True)
save_tab(prime_tab, "tp2_pure_premium_combinations")
print(prime_tab.round(2))

# Choose best combination
best = prime_tab.iloc[0]
best_freq = best["freq_model"]; best_sev = best["sev_model"]
print(f"\nBest combination (by RMSE charge): {best_freq} × {best_sev}")
print(f"Mean annualized pure premium = {best['mean_prime_annualized']:.2f} €")

# %% [markdown]
# ## TP2 - Benchmark marché assurance auto France 2025-2026

# %%
# Source: France Assureurs (ex-FFA), baromètres LeLynx/LesFurets/Assurland
# Primes moyennes auto RC seule (tiers) en France:
#   - Moyenne 2024: ~520€/an (tous risques), ~340€/an (tiers)
#   - Moyenne 2025: estimation ~550€/an tous risques, ~360€/an tiers
# Note: nos primes pures ne contiennent PAS les chargements commerciaux/
#       sécurité/gestion (~30-50% au-dessus de la prime pure)
benchmark = pd.DataFrame({
    "segment": ["Tiers simple (RC)", "Tiers + (moyen)", "Tous risques"],
    "market_mean_premium_EUR_2024": [340, 470, 520],
    "market_mean_premium_EUR_2025est": [360, 490, 550],
    "loading_factor_assumed": [0.35, 0.35, 0.35],
    "implied_pure_premium_2024": [340 / 1.35, 470 / 1.35, 520 / 1.35],
})
save_tab(benchmark, "tp2_market_benchmark")

# Our pure premium (NegBin × InvGauss typically)
our_prime_annualized = best["mean_prime_annualized"]
benchmark_result = pd.DataFrame({
    "metric": [
        "our_pure_premium_mean_attri+CAT",
        "our_pure_premium_attri_only",
        "surprime_CAT_annualized",
        "market_RC_tiers_pure_premium_implied_2024",
        "gap_vs_market_pct",
    ],
    "value_EUR": [
        our_prime_annualized,
        our_prime_annualized - surprime_cat,
        surprime_cat,
        340 / 1.35,
        (our_prime_annualized - 340 / 1.35) / (340 / 1.35) * 100,
    ],
})
save_tab(benchmark_result, "tp2_benchmark_comparison")
print(benchmark_result.round(2))

# %% [markdown]
# ## Synthèse finale

# %%
summary_final = pd.DataFrame({
    "indicator": [
        "Polices totales (post-nettoyage)",
        "Sinistres totaux",
        "Sinistres attritionnels",
        "Sinistres atypiques (CAT)",
        "Seuil CAT (quantile 99.5%)",
        "Part atypiques / nombre",
        "Part atypiques / montant",
        "Surprime CAT annualisée",
        "Fréquence empirique annuelle (train)",
        "Sévérité moyenne attritionnelle (train)",
        "Best frequency model",
        "Best severity model",
        "Prime pure moyenne attritionnelle+CAT (annuel)",
        "Benchmark marché (RC tiers, estim. prime pure)",
    ],
    "value": [
        f"{len(freq_all):,}",
        f"{len(sev_all):,}",
        f"{len(sev_attri):,}",
        f"{len(sev_atyp):,}",
        f"{thres:,.0f} €",
        f"{len(sev_atyp)/len(sev_all)*100:.2f}%",
        f"{total_cat/total_all*100:.2f}%",
        f"{surprime_cat:.2f} €",
        f"{y_train.sum()/np.exp(off_train).sum():.4f}",
        f"{y_attri_train.mean():.2f} €",
        best_freq,
        best_sev,
        f"{our_prime_annualized:.2f} €",
        f"~{340/1.35:.0f} €",
    ],
})
save_tab(summary_final, "tp2_final_summary")
print(summary_final)

print("\n=== PIPELINE COMPLETED ===")
print(f"Tables: {TABLES}")
print(f"Figures: {FIGURES}")
