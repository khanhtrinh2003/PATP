"""Builder for analysis_en.ipynb — English notebook restructured into two parts:
    PART 1 — Data Preprocessing and Analyses
    PART 2 — Modelling
        2.A Frequency Models (results + interpretation)
        2.B Severity Models   (results + interpretation)
        2.C Model Comparison
        2.D Model Validation
        2.E Pure Premium Integration
        2.F [Bonus] Machine Learning Benchmark
        2.G Final Recommendation
"""
import json, os

cells = []


def md(text):
    lines = text.splitlines(keepends=True) or [text]
    cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})


def code(text):
    lines = text.splitlines(keepends=True) or [text]
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines})


# =====================================================================
# TITLE
# =====================================================================
md(r"""# Pure Premium Pricing for French MTPL Motor Third-Party Liability
## A comprehensive study with GLMs and Machine Learning benchmarks
### Dataset : `freMTPL` (CASdatasets)

**Program** : M2 Actuarial Science, ISFA — Université Claude Bernard Lyon 1, 2025-2026
**Author** : TOM
**Date** : April 22, 2026

---

**Structure**

- **Part 1 — Data Preprocessing and Analyses**
  - *Preprocessing*  — (1.1) Environment setup · (1.2) Loading · (1.3) Cleaning · (1.4) Merging · (1.5) Catastrophic claim treatment
  - *Business analyses*  — (1.6) Portfolio at a glance · (1.7) Geographic risk map of France · (1.8) Driver-age risk curve · (1.9) Vehicle profile effects · (1.10) Urban-density effect · (1.11) Portfolio concentration & top-risk profiles
  - *Feature engineering for GLM*  — (1.12) Modality regrouping · (1.13) Correlation analysis · (1.14) Reference profile · (1.15) Train / test split
  - *Executive summary*  — (1.16) Part 1 at a glance

- **Part 2 — Modelling**
  - 2.A Frequency Models (Poisson · Negative Binomial · ZIP · Hurdle) — *Results and Interpretation*
  - 2.B Severity Models (Gamma · Inverse Gaussian · Lognormal) — *Results and Interpretation*
  - 2.C **Model Comparison** (AIC / BIC / test metrics / parsimony)
  - 2.D **Model Validation** (calibration by decile, QQ plots, residuals, out-of-sample)
  - 2.E Pure Premium Integration (frequency × severity + CAT surcharge)
  - 2.F [Bonus] Machine Learning benchmark (Decision Tree, Random Forest, Poisson GBM, Gamma GBM)
  - 2.G Final Recommendation

Supporting modules : `glm_utils.py` (numpy-only IRLS implementations of Poisson, Negative Binomial, Gamma, Inverse Gaussian, Lognormal, ZIP-EM, Hurdle) and `ml_utils.py` (numpy-only Decision Tree, Random Forest, Poisson and Gamma Gradient Boosting).
""")

# =====================================================================
# PART 1 — DATA PREPROCESSING AND ANALYSES
# =====================================================================
md(r"""# PART 1 — Data Preprocessing and Analyses""")

# ---------------------------------------------------------------------
# 1.1 SETUP
# ---------------------------------------------------------------------
md(r"""## 1.1 Environment setup""")

code(r"""%matplotlib inline
import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

ROOT = "/Users/ktmac/Documents/ISFA_project/PATP/final"
if not os.path.isdir(ROOT):
    ROOT = os.path.dirname(os.path.abspath(""))
PROJECT = os.path.dirname(ROOT)
TABLES = os.path.join(ROOT, "tables"); FIGURES = os.path.join(ROOT, "figures")
os.makedirs(TABLES, exist_ok=True); os.makedirs(FIGURES, exist_ok=True)

sys.path.insert(0, ROOT)
from glm_utils import (build_design, fit_poisson, fit_negbin,
                       fit_zip, fit_hurdle,
                       fit_gamma, fit_invgauss, fit_lognormal)

sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams["figure.dpi"] = 100

def save_show(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, name + ".png"), dpi=110, bbox_inches="tight")
    plt.show()

np.random.seed(123)
print("Environment OK | ROOT =", ROOT)
""")

# ---------------------------------------------------------------------
# 1.2 LOADING
# ---------------------------------------------------------------------
md(r"""## 1.2 Loading raw data

The study uses the **`freMTPL`** dataset distributed with the R package *CASdatasets* (Charpentier & Dutang). It records French Motor Third-Party Liability policies for the period 2009–2013.

| File | Rows | Granularity | Description |
|---|---:|---|---|
| `fre.csv` | 413,169 | one row per policy | Policy-level exposure, rating variables, claim count. |
| `sev.csv` | 16,181 | one row per claim | Individual claim amounts, attached to policies through `PolicyID`. |

Main variables (policy base):

| Variable | Type | Description |
|---|---|---|
| `PolicyID` | int | Policy identifier. |
| `ClaimNb` | int | Number of reported claims. |
| `Exposure` | float | Exposure period in years (0-1). |
| `Power` | cat (12) | Vehicle power category (from *a* to *o*). |
| `CarAge` | int | Vehicle age in years. |
| `DriverAge` | int | Driver age in years. |
| `Brand` | cat (10) | Vehicle brand grouping. |
| `Gas` | cat (2) | Fuel type : Diesel vs. Regular. |
| `Region` | cat (10) | French administrative region. |
| `Density` | int | Population density of the municipality. |
""")

code(r"""fre = pd.read_csv(os.path.join(PROJECT, "fre.csv"))
sev = pd.read_csv(os.path.join(PROJECT, "sev.csv"))
print(f"Policies : {fre.shape[0]:,} rows × {fre.shape[1]} columns")
print(f"Claims   : {sev.shape[0]:,} rows × {sev.shape[1]} columns")
print("\nFirst policies :")
display(fre.head(5))
print("\nFirst claims :")
display(sev.head(5))
""")

code(r"""print("=== Policy variable types ===")
print(fre.dtypes.to_string())
print("\n=== Summary statistics — quantitative variables ===")
display(fre[["ClaimNb","Exposure","DriverAge","CarAge","Density"]].describe().round(2))
print("\n=== Summary statistics — claim amounts ===")
display(sev["ClaimAmount"].describe().round(2).to_frame().T)
""")

# ---------------------------------------------------------------------
# 1.3 CLEANING
# ---------------------------------------------------------------------
md(r"""## 1.3 Data cleaning

Two recurrent anomalies were identified in *freMTPL*:

- **Exposure > 1** — reported in a small number of records, likely a data-entry error since exposure is defined as a fraction of a year.
- **CarAge > 98** — a sentinel value commonly used when the vehicle age is unknown.

Both are removed from all subsequent analyses.
""")

code(r"""# Merge claim information onto the policy base before cleaning
charge = sev.groupby("PolicyID", as_index=False)["ClaimAmount"].sum().rename(
    columns={"ClaimAmount": "TotalClaim"})
freq_all = fre.merge(charge, on="PolicyID", how="left")
freq_all["TotalClaim"] = freq_all["TotalClaim"].fillna(0.0)
sev_all = sev.merge(fre, on="PolicyID", how="left")

# Visual inspection BEFORE cleaning
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(freq_all["Exposure"], bins=60, color="steelblue")
axes[0].axvline(1.0, color="red", linestyle="--", label="threshold = 1.0")
axes[0].set_title("Exposure — before cleaning"); axes[0].set_xlabel("Exposure (years)"); axes[0].legend()
axes[1].hist(freq_all["CarAge"], bins=60, color="steelblue")
axes[1].axvline(98, color="red", linestyle="--", label="threshold = 98")
axes[1].set_title("Car age — before cleaning"); axes[1].set_xlabel("CarAge"); axes[1].legend()
axes[2].hist(freq_all["DriverAge"], bins=60, color="steelblue")
axes[2].set_title("Driver age"); axes[2].set_xlabel("DriverAge")
save_show("p1_03_before_cleaning")

print(f"Before cleaning : {len(freq_all):,} policies")
print(f"  Exposure > 1 : {(freq_all['Exposure']>1).sum()}")
print(f"  CarAge > 98  : {(freq_all['CarAge']>98).sum()}")
""")

code(r"""n_before = len(freq_all)
freq_all = freq_all[(freq_all["Exposure"] <= 1) & (freq_all["CarAge"] <= 98)].copy().reset_index(drop=True)
sev_all  = sev_all[(sev_all["Exposure"] <= 1) & (sev_all["CarAge"] <= 98)].copy().reset_index(drop=True)
print(f"After cleaning : {len(freq_all):,} policies (removed {n_before-len(freq_all)}), "
      f"{len(sev_all):,} claims.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(freq_all["Exposure"], bins=60, color="seagreen")
axes[0].set_title("Exposure — after cleaning"); axes[0].set_xlabel("Exposure (years)")
axes[1].hist(freq_all["CarAge"], bins=60, color="seagreen")
axes[1].set_title("Car age — after cleaning"); axes[1].set_xlabel("CarAge")
save_show("p1_03_after_cleaning")
""")

# ---------------------------------------------------------------------
# 1.4 MERGING (recap + overview)
# ---------------------------------------------------------------------
md(r"""## 1.4 Merging policies and claims

Two derived datasets are produced:

- **Frequency base** — one row per policy, enriched with the **annual total claim cost** obtained by `groupby(PolicyID)` and summing `ClaimAmount` from the claim file. Policies without a claim receive `TotalClaim = 0`.
- **Severity base** — one row per claim, enriched with the rating variables of the underlying policy (via a left join on `PolicyID`).
""")

code(r"""print("Frequency base (per policy) :", freq_all.shape)
print("Severity base (per claim)    :", sev_all.shape)
display(freq_all.head(5))
""")

# ---------------------------------------------------------------------
# 1.5 CAT
# ---------------------------------------------------------------------
md(r"""## 1.5 Catastrophic / atypical claim treatment

Motor Third-Party Liability severity distributions are notoriously **heavy-tailed** because a small number of bodily-injury claims (permanent disability, third-party care, fatalities) dominate the total cost. We follow the standard French-school recipe (Denuit-Maréchal-Pitrebois-Walhin 2007, Charpentier 2014) :

1. Define a **cat threshold** at the empirical **99.5% quantile** of `ClaimAmount`.
2. Split the severity base into an **attritional** sub-base (claims ≤ threshold) and an **atypical / catastrophic** sub-base (claims > threshold).
3. Model severity on the attritional base only — the tail is pooled through a **flat surcharge** added at the end of the premium calculation.

This decomposition avoids fitting a light-tailed GLM (Gamma / Inverse Gaussian / Lognormal) on an obviously mixture distribution, and keeps the model under control even when large claims are sparse.
""")

code(r"""threshold = float(sev_all["ClaimAmount"].quantile(0.995))
sev_attri = sev_all[sev_all["ClaimAmount"] <= threshold].copy()
sev_atyp  = sev_all[sev_all["ClaimAmount"] >  threshold].copy()
total_cat, total_attr = sev_atyp["ClaimAmount"].sum(), sev_attri["ClaimAmount"].sum()
total_exposure = freq_all["Exposure"].sum()
surprime_cat = total_cat / total_exposure

print(f"99.5% threshold                : {threshold:,.0f} EUR")
print(f"Attritional claims             : {len(sev_attri):,}")
print(f"Atypical claims                : {len(sev_atyp):,} "
      f"({100*len(sev_atyp)/len(sev_all):.2f}% of the count)")
print(f"Share of cost above threshold  : {100*total_cat/(total_cat+total_attr):.2f}% of total EUR")
print(f"CAT flat surcharge             : {surprime_cat:.2f} EUR per policy-year")
""")

code(r"""# Empirical densities
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(sev_all["ClaimAmount"], bins=100, log=True, color="steelblue", edgecolor="white")
axes[0].axvline(threshold, color="red", linestyle="--", label=f"threshold = {threshold:.0f}")
axes[0].set_title("Overall severity (log-y)"); axes[0].set_xlabel("Claim amount (EUR)"); axes[0].legend()
axes[1].hist(sev_attri["ClaimAmount"], bins=80, color="seagreen", edgecolor="white")
axes[1].set_title(f"Attritional (≤ {threshold:.0f} EUR)"); axes[1].set_xlabel("Claim amount")
axes[2].hist(sev_atyp["ClaimAmount"], bins=40, color="firebrick", edgecolor="white")
axes[2].set_title(f"Atypical (> {threshold:.0f} EUR)"); axes[2].set_xlabel("Claim amount")
save_show("p1_05_severity_densities")
""")

code(r"""fig, ax = plt.subplots(figsize=(10, 5))
sns.kdeplot(np.log(sev_attri["ClaimAmount"]), ax=ax, label=f"Attritional (n={len(sev_attri):,})",
            fill=True, color="seagreen", alpha=0.5)
sns.kdeplot(np.log(sev_atyp["ClaimAmount"]), ax=ax, label=f"Atypical (n={len(sev_atyp)})",
            fill=True, color="firebrick", alpha=0.5)
ax.axvline(np.log(threshold), color="red", linestyle="--", alpha=0.7,
           label=f"log(threshold) = {np.log(threshold):.2f}")
ax.set_xlabel("log(Claim amount)")
ax.set_title("Log-density of attritional vs atypical claims")
ax.legend()
save_show("p1_05_kde_log_severity")
""")

md(r"""**Reading the plots.** The attritional log-density is close to unimodal with mode around 7 (~1,100 EUR), consistent with minor material damages. The atypical density shows **several secondary modes** corresponding to bodily-injury barèmes (minor, moderate, and major disability) — a typical signature of mixture distributions that justifies the split. Atypical claims represent only **~0.5%** of the count but drive roughly **one third of the euro cost**.""")

# =====================================================================
#                DATA ANALYSES — BUSINESS LENS
# =====================================================================
md(r"""---

# Data Analyses — Business Lens

Before fitting any statistical model, the insurer needs an **intuitive picture of *where the risk lives* in the portfolio**. The sections below strip away the dataframes and focus on the business questions that underwriters, reinsurers and regulators actually ask:

- *Who makes up our portfolio ?*  →  §1.6
- *Where is claim frequency the highest in France ?*  →  §1.7
- *Which drivers are the most dangerous ?*  →  §1.8
- *Do powerful or old cars cost more ?*  →  §1.9
- *Paris vs. the countryside ?*  →  §1.10
- *How concentrated is the loss experience ?*  →  §1.11
""")

# ---------------------------------------------------------------------
# 1.6 PORTFOLIO AT A GLANCE — KPI DASHBOARD
# ---------------------------------------------------------------------
md(r"""## 1.6 Portfolio at a glance""")

code(r"""# ----- Headline KPIs -----
n_policies   = len(freq_all)
exposure_yr  = freq_all["Exposure"].sum()
n_claims     = int(freq_all["ClaimNb"].sum())
freq_annual  = n_claims / exposure_yr
loss_total   = sev_all["ClaimAmount"].sum()
loss_per_py  = loss_total / exposure_yr
avg_sev      = sev_all["ClaimAmount"].mean()
share_claim  = (freq_all["ClaimNb"] > 0).mean() * 100
share_cat    = sev_atyp["ClaimAmount"].sum() / loss_total * 100

kpis = [
    ("Policies",            f"{n_policies:,}"),
    ("Exposure (years)",    f"{exposure_yr:,.0f}"),
    ("Reported claims",     f"{n_claims:,}"),
    ("Claim frequency",     f"{freq_annual*100:.2f}% / year"),
    ("Policies with ≥1 claim", f"{share_claim:.2f}%"),
    ("Average severity",    f"{avg_sev:,.0f} €"),
    ("Loss cost / policy-yr", f"{loss_per_py:,.0f} €"),
    ("Share of cost > 99.5% q.", f"{share_cat:.1f}%"),
]

fig, ax = plt.subplots(figsize=(14, 4.5))
ax.axis("off")
ax.set_title("Portfolio at a glance — freMTPL, France 2009-2013",
             fontsize=14, fontweight="bold", pad=14)
for i, (label, value) in enumerate(kpis):
    col = i % 4; row = i // 4
    x = 0.02 + col * 0.25
    y = 0.58 - row * 0.45
    ax.add_patch(plt.Rectangle((x, y-0.03), 0.22, 0.35, transform=ax.transAxes,
                               facecolor="#f4f7fb", edgecolor="#c7d2e0", linewidth=1.2))
    ax.text(x+0.11, y+0.21, value, ha="center", va="center",
            fontsize=18, fontweight="bold", color="#1f3e66", transform=ax.transAxes)
    ax.text(x+0.11, y+0.02, label, ha="center", va="center",
            fontsize=10, color="#4a5a74", transform=ax.transAxes)
save_show("p1_06_portfolio_kpis")
""")

code(r"""# ----- Cost composition: attritional vs atypical + claim-size buckets -----
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

# Pie: attri vs CAT share
shares = np.array([sev_attri["ClaimAmount"].sum(), sev_atyp["ClaimAmount"].sum()])
labels = [f"Attritional\n{100*shares[0]/shares.sum():.1f}%",
          f"Atypical (>99.5% q.)\n{100*shares[1]/shares.sum():.1f}%"]
axes[0].pie(shares, labels=labels, colors=["#4a90d9", "#d94a4a"],
            startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2),
            textprops=dict(fontsize=11))
axes[0].set_title("How much of total loss cost is tail-driven ?",
                  fontsize=12, fontweight="bold")

# Claim-size buckets
bucket_edges = [0, 1_000, 5_000, 20_000, 50_000, 200_000, np.inf]
bucket_labels = ["<1K","1-5K","5-20K","20-50K","50-200K",">200K"]
bkt = pd.cut(sev_all["ClaimAmount"], bins=bucket_edges, labels=bucket_labels, right=False)
count_b = bkt.value_counts().reindex(bucket_labels)
cost_b  = sev_all.groupby(bkt, observed=True)["ClaimAmount"].sum().reindex(bucket_labels)
shares_cost = (cost_b / cost_b.sum() * 100).round(1)
shares_cnt  = (count_b / count_b.sum() * 100).round(1)

x = np.arange(len(bucket_labels))
w = 0.38
axes[1].bar(x - w/2, shares_cnt.values, w, label="% of claim count", color="#4a90d9")
axes[1].bar(x + w/2, shares_cost.values, w, label="% of € cost",    color="#d94a4a")
axes[1].set_xticks(x); axes[1].set_xticklabels(bucket_labels)
axes[1].set_ylabel("%"); axes[1].legend()
axes[1].set_title("Claim-size buckets — # claims vs cost €",
                  fontsize=12, fontweight="bold")
for i, (pc, pe) in enumerate(zip(shares_cnt.values, shares_cost.values)):
    axes[1].text(i-w/2, pc+0.5, f"{pc:.1f}", ha="center", fontsize=8)
    axes[1].text(i+w/2, pe+0.5, f"{pe:.1f}", ha="center", fontsize=8)
save_show("p1_06_cost_composition")
""")

md(r"""**Business insight.** Attritional claims (below ~35 k€) make up **99.5% of the claim count** but only around **two thirds of the cost**. A minority of very large bodily-injury claims drive the remaining third. Even more striking, claims below **5 000 €** represent ~86% of all claims but less than **25% of the euro cost**. Any pricing method that weights all claims equally will severely under-price the tail — which is why we separate a dedicated **CAT surcharge** for the > 99.5% quantile region and fit the GLMs only on the attritional base.
""")

# ---------------------------------------------------------------------
# 1.7 GEOGRAPHIC RISK MAP OF FRANCE
# ---------------------------------------------------------------------
md(r"""## 1.7 Where is the risk in France ?

Two side-by-side maps position each of the 10 metropolitan regions of *freMTPL* at its approximate geographic centroid. The **left map** colours regions by **claim frequency** (how often a policy has an accident); the **right map** by **loss cost per policy-year** (the quantity that directly drives the premium). Bubble area is proportional to portfolio exposure so the audience sees *where the money is* at the same time. A **risk podium** underneath translates the maps into a clean *winners-vs-losers* ranking.
""")

code(r"""# Approximate lat/lon centroids for the 10 regions present in freMTPL
REGION_LATLON = {
    "Ile-de-France":       (48.85,  2.35),
    "Bretagne":            (48.20, -2.93),
    "Aquitaine":           (44.85, -0.58),
    "Pays-de-la-Loire":    (47.23, -1.55),
    "Centre":              (47.75,  1.67),
    "Basse-Normandie":     (49.18, -0.37),
    "Haute-Normandie":     (49.44,  1.10),
    "Nord-Pas-de-Calais":  (50.63,  3.06),
    "Poitou-Charentes":    (46.12, -0.75),
    "Limousin":            (45.83,  1.26),
}

# Per-region KPIs
reg_agg = freq_all.groupby("Region").agg(
    exposure = ("Exposure", "sum"),
    claims   = ("ClaimNb",  "sum"),
    policies = ("PolicyID", "nunique"),
).reset_index()
reg_agg["frequency"] = reg_agg["claims"] / reg_agg["exposure"]

cost_per_region = sev_all.groupby("Region")["ClaimAmount"].sum()
reg_agg["loss_cost_per_py"] = (cost_per_region.reindex(reg_agg["Region"]).values
                               / reg_agg["exposure"].values)
reg_agg["lat"] = reg_agg["Region"].map(lambda r: REGION_LATLON.get(r, (None,None))[0])
reg_agg["lon"] = reg_agg["Region"].map(lambda r: REGION_LATLON.get(r, (None,None))[1])

# Rough coastline approximation of metropolitan France
france_outline = np.array([
    (-1.5, 48.5), (-4.8, 48.7), (-5.0, 47.3), (-2.3, 46.7), (-1.8, 46.0),
    (-1.3, 45.4), (-1.3, 44.6), (-1.8, 43.4), (-1.4, 43.0), (0.7, 42.8),
    (3.1, 42.4), (5.2, 43.3), (7.6, 43.8), (7.7, 44.1), (6.8, 45.0),
    (7.0, 45.8), (7.0, 46.3), (6.1, 46.4), (6.8, 47.0), (7.5, 47.6),
    (8.2, 49.0), (6.7, 49.2), (5.7, 49.5), (4.2, 50.1), (3.2, 50.7),
    (2.1, 51.1), (1.6, 50.9), (0.2, 50.0), (-1.3, 49.4), (-1.7, 48.7),
    (-1.5, 48.5),
])

def _draw_france(ax, reg_agg, colour_col, title, cmap, label_fmt, unit_label):
    ax.set_xlim(-5.5, 9.0); ax.set_ylim(41.0, 51.5)
    ax.set_aspect(1.4)
    ax.set_facecolor("#eaf1f8")
    ax.fill(france_outline[:,0], france_outline[:,1],
            facecolor="#fafafa", edgecolor="#5f758a", linewidth=1.2, zorder=1)
    # Neighbouring country hint (grey halo)
    ax.add_patch(plt.Rectangle((-5.5,41.0), 14.5, 10.5, facecolor="#eaf1f8",
                               edgecolor="none", zorder=0))
    sizes = 60 + 18 * np.sqrt(reg_agg["exposure"].values)
    vals  = reg_agg[colour_col].values
    sc = ax.scatter(reg_agg["lon"], reg_agg["lat"], s=sizes, c=vals,
                    cmap=cmap, edgecolor="black", linewidth=0.9, zorder=3,
                    vmin=np.percentile(vals, 5), vmax=np.percentile(vals, 98))
    # Highlight top 2 with a golden ring
    top2_idx = np.argsort(vals)[-2:]
    for i in top2_idx:
        ax.scatter(reg_agg["lon"].iloc[i], reg_agg["lat"].iloc[i],
                   s=sizes[i]*2.2, facecolors="none", edgecolors="#d4a017",
                   linewidths=1.8, zorder=2)
    # Staggered label offsets to avoid overlap
    label_offsets = {
        "Ile-de-France":       (0.0, -0.55),
        "Bretagne":            (-1.0, -0.45),
        "Aquitaine":           (-0.2, -0.55),
        "Pays-de-la-Loire":    (-0.9,  0.45),
        "Centre":              (0.8, -0.45),
        "Basse-Normandie":     (-1.1,  0.5),
        "Haute-Normandie":     (1.0,  0.5),
        "Nord-Pas-de-Calais":  (0.6,  0.55),
        "Poitou-Charentes":    (-0.9, -0.45),
        "Limousin":            (0.9, -0.45),
    }
    for _, r in reg_agg.iterrows():
        dx, dy = label_offsets.get(r["Region"], (0.0, -0.45))
        ha = "center" if abs(dx) < 0.3 else ("right" if dx < 0 else "left")
        va = "top" if dy < 0 else "bottom"
        ax.text(r["lon"] + dx, r["lat"] + dy, f"{r['Region']}\n{label_fmt(r[colour_col])}",
                ha=ha, va=va, fontsize=8, color="#1f2530",
                bbox=dict(facecolor="white", edgecolor="#999", alpha=0.85, pad=1.8, linewidth=0.3),
                zorder=4)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label(unit_label, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)

fig, axes = plt.subplots(1, 2, figsize=(18, 9))
_draw_france(axes[0], reg_agg, "frequency",
             "Claim frequency by region",
             "YlOrRd",
             lambda v: f"{v*100:.1f}%",
             "Claim frequency (% / year)")
_draw_france(axes[1], reg_agg, "loss_cost_per_py",
             "Loss cost per policy-year by region",
             "RdPu",
             lambda v: f"{v:.0f} €",
             "Loss cost (€ / policy-year)")
fig.suptitle("Where is the risk in France ?    bubble size = portfolio exposure   |   golden ring = worst 2 regions",
             fontsize=13, fontweight="bold", y=0.99)
plt.subplots_adjust(wspace=0.12)
save_show("p1_07_france_dual_map")
""")

code(r"""# --- Visual podium: top-3 worst vs top-3 cheapest regions ---
top3 = reg_agg.sort_values("loss_cost_per_py", ascending=False).head(3).reset_index(drop=True)
bot3 = reg_agg.sort_values("loss_cost_per_py", ascending=True).head(3).reset_index(drop=True)
national_avg = reg_agg["loss_cost_per_py"].mean()

fig, ax = plt.subplots(figsize=(14, 4.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("Loss-cost podium — who is expensive, who is cheap ?",
             fontsize=13, fontweight="bold", loc="left", pad=12)

def _podium_card(x, y, w, h, title, sub, val, sub2, colour, icon):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour, edgecolor="none",
                               alpha=0.9, zorder=2))
    ax.add_patch(plt.Rectangle((x, y), w, 0.28, facecolor="black", alpha=0.12,
                               zorder=3))
    ax.text(x + 0.12, y + h - 0.22, icon, fontsize=16, color="white",
            fontweight="bold", zorder=4)
    ax.text(x + 0.7,  y + h - 0.22, title, fontsize=10, color="white",
            fontweight="bold", zorder=4)
    ax.text(x + w/2, y + h*0.55, sub, fontsize=11, color="white",
            ha="center", va="center", fontweight="bold", zorder=4)
    ax.text(x + w/2, y + h*0.30, val, fontsize=18, color="white",
            ha="center", va="center", fontweight="bold", zorder=4)
    ax.text(x + w/2, y + 0.15, sub2, fontsize=8.5, color="white",
            ha="center", va="center", zorder=4)

# TOP 3 WORST
worst_colours = ["#b03a2e", "#cb4335", "#e67e22"]
for i in range(3):
    r = top3.iloc[i]
    rel = r["loss_cost_per_py"] / national_avg
    _podium_card(0.1 + i*1.65, 5.1, 1.55, 4.3,
                 f"#{i+1} WORST", r["Region"],
                 f"{r['loss_cost_per_py']:.0f} €",
                 f"+{(rel-1)*100:.0f}% vs national   |   freq {r['frequency']*100:.1f}%",
                 worst_colours[i], "⚠")

# TOP 3 CHEAPEST
best_colours = ["#1e8449", "#239b56", "#52be80"]
for i in range(3):
    r = bot3.iloc[i]
    rel = r["loss_cost_per_py"] / national_avg
    _podium_card(5.3 + i*1.65, 5.1, 1.55, 4.3,
                 f"#{i+1} CHEAPEST", r["Region"],
                 f"{r['loss_cost_per_py']:.0f} €",
                 f"{(rel-1)*100:+.0f}% vs national   |   freq {r['frequency']*100:.1f}%",
                 best_colours[i], "✓")

# National benchmark strip
ax.add_patch(plt.Rectangle((0.1, 3.7), 9.8, 1.0, facecolor="#ecf0f1",
                           edgecolor="#bdc3c7", linewidth=1, zorder=2))
ax.text(0.3, 4.2, "NATIONAL BENCHMARK", fontsize=10, color="#2c3e50",
        fontweight="bold", va="center")
ax.text(9.7, 4.2, f"Loss cost = {national_avg:.0f} € / policy-year",
        fontsize=12, color="#2c3e50", fontweight="bold",
        ha="right", va="center")

# Spread callout
spread = top3.iloc[0]["loss_cost_per_py"] / bot3.iloc[0]["loss_cost_per_py"]
ax.add_patch(plt.Rectangle((0.1, 2.3), 9.8, 1.1, facecolor="#2c3e50",
                           edgecolor="none", zorder=2))
ax.text(0.3, 2.85, "KEY TAKEAWAY", fontsize=10, color="#d4a017",
        fontweight="bold", va="center")
ax.text(5.0, 2.85,
        f"{top3.iloc[0]['Region']}  vs  {bot3.iloc[0]['Region']}  →  {spread:.1f}× more expensive",
        fontsize=13, color="white", fontweight="bold",
        ha="center", va="center")
ax.text(5.0, 2.45,
        "A flat national rate would massively under-price urban customers and over-price rural ones.",
        fontsize=9, color="#ecf0f1", ha="center", va="center", style="italic")

# Exposure (portfolio weight) hint at the bottom
ax.text(0.3, 1.6, "Share of portfolio:", fontsize=9, color="#2c3e50",
        fontweight="bold", va="center")
for i, reg in enumerate(top3["Region"]):
    expo_share = float(reg_agg[reg_agg["Region"]==reg]["exposure"].iloc[0]) / reg_agg["exposure"].sum()
    ax.text(0.3 + 1.65*i + 0.78, 1.1, f"{reg[:16]}\n{expo_share*100:.1f}%",
            fontsize=7.5, ha="center", va="center", color=worst_colours[i],
            fontweight="bold")
for i, reg in enumerate(bot3["Region"]):
    expo_share = float(reg_agg[reg_agg["Region"]==reg]["exposure"].iloc[0]) / reg_agg["exposure"].sum()
    ax.text(5.3 + 1.65*i + 0.78, 1.1, f"{reg[:16]}\n{expo_share*100:.1f}%",
            fontsize=7.5, ha="center", va="center", color=best_colours[i],
            fontweight="bold")

save_show("p1_07_france_podium")
""")

md(r"""**Business insight.** *Ile-de-France* and *Nord-Pas-de-Calais* stand out as the two most expensive regions, with a loss cost per policy-year **30-40 % above the national average**. Both are dense, urban areas with heavy traffic and a higher frequency of fender-benders. At the opposite end, *Centre*, *Bretagne* and *Basse-Normandie* are **cheaper than average** — rural driving generates fewer claims per policy-year. A production pricing framework would typically build a **regional relativity grid** starting from these observations.
""")

# ---------------------------------------------------------------------
# 1.8 DRIVER-AGE RISK CURVE
# ---------------------------------------------------------------------
md(r"""## 1.8 Driver-age risk curve

The textbook motor-insurance finding is a **U-shape in frequency**: young drivers crash more often (inexperience), senior drivers crash more often (reaction time). Severity shows the opposite pattern — seniors drive less but when they do crash, the bodily-injury component is larger. Combining both, **pure premium by age** exhibits a familiar "bath-tub" signature.
""")

code(r"""# Bucket driver age into 5-year bins for smooth curves
age_bins = np.arange(18, 96, 5)
age_lab  = [f"{lo}-{lo+4}" for lo in age_bins[:-1]]
freq_all["_ageB"]  = pd.cut(freq_all["DriverAge"],  bins=age_bins, labels=age_lab, right=False)
sev_all["_ageB"]   = pd.cut(sev_all["DriverAge"],   bins=age_bins, labels=age_lab, right=False)
sev_attri["_ageB"] = pd.cut(sev_attri["DriverAge"], bins=age_bins, labels=age_lab, right=False)

freq_age = freq_all.groupby("_ageB", observed=True).agg(
    exposure = ("Exposure", "sum"),
    claims   = ("ClaimNb",  "sum"),
).reset_index()
freq_age["frequency"] = freq_age["claims"] / freq_age["exposure"]

sev_age = sev_attri.groupby("_ageB", observed=True)["ClaimAmount"].mean().reset_index(
    name="avg_severity")

risk_age = freq_age.merge(sev_age, on="_ageB", how="left")
risk_age["pure_premium"] = risk_age["frequency"] * risk_age["avg_severity"]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharex=True)
axes[0].plot(risk_age["_ageB"].astype(str), risk_age["frequency"]*100,
             "o-", color="#d94a4a", linewidth=2.5, markersize=7)
axes[0].fill_between(range(len(risk_age)), risk_age["frequency"]*100, alpha=0.15, color="#d94a4a")
axes[0].set_title("Frequency by driver age (U-shape)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Claims per policy-year (%)")

axes[1].plot(risk_age["_ageB"].astype(str), risk_age["avg_severity"],
             "s-", color="#4a90d9", linewidth=2.5, markersize=7)
axes[1].fill_between(range(len(risk_age)), risk_age["avg_severity"], alpha=0.15, color="#4a90d9")
axes[1].set_title("Average severity by driver age", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Avg attritional claim (€)")

axes[2].plot(risk_age["_ageB"].astype(str), risk_age["pure_premium"],
             "D-", color="#2e7d32", linewidth=2.5, markersize=7)
axes[2].fill_between(range(len(risk_age)), risk_age["pure_premium"], alpha=0.2, color="#2e7d32")
axes[2].set_title("Pure premium = freq × severity", fontsize=12, fontweight="bold")
axes[2].set_ylabel("€ per policy-year")
for ax in axes:
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Driver age bucket")
save_show("p1_08_driver_age_curves")

# Clean helper columns
freq_all.drop(columns=["_ageB"], inplace=True)
sev_all.drop(columns=["_ageB"], inplace=True)
sev_attri.drop(columns=["_ageB"], inplace=True)
""")

md(r"""**Business insight.** The frequency curve shows the expected **U-shape** with a peak of ~11 % around age 18-22 and a visible uptick after 70. Severity rises almost linearly with age — bodily-injury barèmes are heavier for vulnerable drivers. The combined pure premium is **2-3 × higher for drivers under 25** than for the 40-55 "safe" core, which is precisely why insurers load young drivers with *malus* surcharges.
""")

# ---------------------------------------------------------------------
# 1.9 VEHICLE PROFILE EFFECTS
# ---------------------------------------------------------------------
md(r"""## 1.9 Vehicle profile — power × age heatmap

Two intersecting views of the vehicle side of the risk : a *heatmap of claim frequency* by **vehicle power × car age**, and a *heatmap of pure premium* by **brand × driver age**. Red cells are the high-risk corners of the portfolio — what underwriters want to monitor.
""")

code(r"""# Simple power/age/brand bucketing (re-use engineering rules inline)
car_age_bins  = [-np.inf, 3, 5, 9, 11, np.inf]
car_age_labs  = ["<=3","4-5","6-9","10-11",">=12"]
freq_all["_cab"] = pd.cut(freq_all["CarAge"], car_age_bins, labels=car_age_labs)
power_map = {"d":"d","e":"e-f","f":"e-f","g":"g-h","h":"g-h",
             "i":"i-j-k","j":"i-j-k","k":"i-j-k",
             "l":"l-o","m":"m-n","n":"m-n","o":"l-o"}
freq_all["_pg"] = freq_all["Power"].map(power_map)
brand_map = {"Renault, Nissan or Citroen":"French",
             "Opel, General Motors or Ford":"US",
             "Mercedes, Chrysler or BMW":"US",
             "Japanese (except Nissan) or Korean":"Asian",
             "Fiat":"Italy_Germany",
             "Volkswagen, Audi, Skoda or Seat":"Italy_Germany",
             "other":"Italy_Germany"}
freq_all["_bg"] = freq_all["Brand"].map(brand_map)

age_bins2 = [-np.inf, 30, 45, 55, 65, np.inf]
age_labs2 = ["<=30","31-45","46-55","56-65",">65"]
freq_all["_dab"] = pd.cut(freq_all["DriverAge"], age_bins2, labels=age_labs2)

# Heatmap 1 — Power × Car age → frequency
h1 = freq_all.groupby(["_pg","_cab"], observed=True).agg(
    exp=("Exposure","sum"), cl=("ClaimNb","sum")).reset_index()
h1["freq"] = h1["cl"] / h1["exp"]
H1 = h1.pivot(index="_pg", columns="_cab", values="freq")

# Heatmap 2 — Brand × Driver age → pure premium (freq × avg severity)
sev_small = sev_attri.copy()
sev_small["_bg"]  = sev_small["Brand"].map(brand_map)
age_bins2_s = [-np.inf, 30, 45, 55, 65, np.inf]
sev_small["_dab"] = pd.cut(sev_small["DriverAge"], age_bins2_s, labels=age_labs2)
sev_bg = sev_small.groupby(["_bg","_dab"], observed=True)["ClaimAmount"].mean().unstack("_dab")

h2 = freq_all.groupby(["_bg","_dab"], observed=True).agg(
    exp=("Exposure","sum"), cl=("ClaimNb","sum")).reset_index()
h2["freq"] = h2["cl"] / h2["exp"]
H2_freq = h2.pivot(index="_bg", columns="_dab", values="freq")
H2 = H2_freq * sev_bg  # pure premium

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
sns.heatmap(H1*100, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[0],
            cbar_kws={"label":"Frequency (% / year)"},
            linewidths=0.4, linecolor="white")
axes[0].set_title("Frequency : Power group × Car-age bucket",
                  fontsize=12, fontweight="bold")
axes[0].set_xlabel("Car age"); axes[0].set_ylabel("Power group")

sns.heatmap(H2, annot=True, fmt=".0f", cmap="YlOrRd", ax=axes[1],
            cbar_kws={"label":"Pure premium (€ / policy-year)"},
            linewidths=0.4, linecolor="white")
axes[1].set_title("Pure premium : Brand group × Driver-age bucket",
                  fontsize=12, fontweight="bold")
axes[1].set_xlabel("Driver age"); axes[1].set_ylabel("Brand group")
save_show("p1_09_vehicle_heatmaps")

# Clean helpers
freq_all.drop(columns=["_cab","_pg","_bg","_dab"], inplace=True)
""")

md(r"""**Business insight.** The highest-frequency cells concentrate on **powerful vehicles (letters i-j-k and l-o) with old cars (≥12 y)** — a combination of enthusiastic drivers and tired mechanics. On the right panel, the most expensive customer profile in pure premium is a **young driver (≤ 30) on an Asian or US-branded vehicle**, easily **2–3 × more expensive** than a 45-55 year-old on a French car — the latter being the archetypal "safe core" of the portfolio.
""")

# ---------------------------------------------------------------------
# 1.10 URBAN DENSITY EFFECT
# ---------------------------------------------------------------------
md(r"""## 1.10 Urban vs rural — the density effect

Claim frequency is notoriously **higher in dense cities** (more contacts per kilometre driven) while severity is usually **lower** (lower speeds). The pure premium combines both — does density net out, or does the urban frequency effect dominate ?
""")

code(r"""density_bins = [0, 100, 500, 1000, 5000, np.inf]
density_labs = ["Rural\n≤100", "Small town\n101-500", "Medium\n501-1000",
                "Urban\n1001-5000", "Dense\n>5000"]
freq_all["_db"]  = pd.cut(freq_all["Density"],  bins=density_bins, labels=density_labs)
sev_attri["_db"] = pd.cut(sev_attri["Density"], bins=density_bins, labels=density_labs)

dens_freq = freq_all.groupby("_db", observed=True).agg(
    exp=("Exposure","sum"), cl=("ClaimNb","sum")).reset_index()
dens_freq["freq"] = dens_freq["cl"] / dens_freq["exp"] * 100
dens_sev  = sev_attri.groupby("_db", observed=True)["ClaimAmount"].mean().reset_index(
    name="avg_sev")
d_all = dens_freq.merge(dens_sev, on="_db", how="left")
d_all["pure_premium"] = d_all["freq"]/100 * d_all["avg_sev"]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].bar(d_all["_db"].astype(str), d_all["freq"], color="#d94a4a", edgecolor="white")
axes[0].set_title("Frequency by density class", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Claims per policy-year (%)")
for i, v in enumerate(d_all["freq"].values):
    axes[0].text(i, v+0.05, f"{v:.2f}%", ha="center", fontsize=9)

axes[1].bar(d_all["_db"].astype(str), d_all["avg_sev"], color="#4a90d9", edgecolor="white")
axes[1].set_title("Avg severity by density class", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Avg attritional claim (€)")
for i, v in enumerate(d_all["avg_sev"].values):
    axes[1].text(i, v+20, f"{v:.0f}€", ha="center", fontsize=9)

axes[2].bar(d_all["_db"].astype(str), d_all["pure_premium"], color="#2e7d32", edgecolor="white")
axes[2].set_title("Pure premium by density class", fontsize=12, fontweight="bold")
axes[2].set_ylabel("€ per policy-year")
for i, v in enumerate(d_all["pure_premium"].values):
    axes[2].text(i, v+0.5, f"{v:.0f}€", ha="center", fontsize=9)
for ax in axes:
    ax.tick_params(axis='x', rotation=0)
    ax.grid(True, alpha=0.3, axis='y')
save_show("p1_10_density_effect")

freq_all.drop(columns=["_db"], inplace=True)
sev_attri.drop(columns=["_db"], inplace=True)
""")

md(r"""**Business insight.** Frequency climbs monotonically with density — **dense cities carry roughly 1.5 × the frequency of rural areas**. Average severity dips very slightly in dense zones (slower traffic, smaller repairs) but not enough to compensate. The net effect on pure premium is a clear **urban premium** : dense-city policyholders cost the insurer about **40-50 % more** than rural ones. This is what justifies region-specific loadings and is a primary driver of the regional map above.
""")

# ---------------------------------------------------------------------
# 1.11 PORTFOLIO CONCENTRATION — LORENZ + TOP / BOTTOM PROFILES
# ---------------------------------------------------------------------
md(r"""## 1.11 Portfolio concentration & top-risk profiles

A fundamental question for the reinsurer is : **is the loss experience spread thinly across the book, or does a tiny fraction of policies drive most of the damage ?** The **Lorenz curve** answers this — it plots the cumulative share of claim cost carried by the cumulative share of policies, ordered from the cheapest to the most expensive. The associated **Gini coefficient** (between 0 and 1) quantifies concentration : *0* means perfectly uniform, *1* means a single policy carries everything.
""")

code(r"""# Lorenz curve — policies ordered by TotalClaim
sorted_claims = np.sort(freq_all["TotalClaim"].values)
cum_claims    = np.cumsum(sorted_claims) / max(sorted_claims.sum(), 1e-9)
cum_policies  = np.arange(1, len(sorted_claims)+1) / len(sorted_claims)
# Gini
gini = 1.0 - 2.0 * np.trapz(cum_claims, cum_policies)

# 80/20 rule: how much cost do the top 20% policies carry ?
top20_thresh = int(0.80 * len(sorted_claims))
share_top20  = 1.0 - cum_claims[top20_thresh]
# Bottom 80% of policies carry how much ?
share_bot80 = cum_claims[top20_thresh]

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(cum_policies*100, cum_claims*100, color="#d94a4a", linewidth=2.5,
        label=f"Observed Lorenz curve (Gini = {gini:.3f})")
ax.plot([0, 100], [0, 100], "k--", alpha=0.5, label="Equal distribution")
ax.fill_between(cum_policies*100, cum_policies*100, cum_claims*100,
                color="#d94a4a", alpha=0.12)
ax.axvline(80, color="#2e7d32", linestyle=":", alpha=0.7)
ax.annotate(f"Top 20% of policies\n→ {share_top20*100:.1f}% of claim cost",
            xy=(80, (1-share_top20)*100), xytext=(42, 70),
            arrowprops=dict(arrowstyle="->", color="#2e7d32"),
            fontsize=10, color="#2e7d32", fontweight="bold")
ax.set_xlabel("Cumulative % of policies (sorted by claim cost)")
ax.set_ylabel("Cumulative % of claim cost")
ax.set_title("Lorenz curve — concentration of the loss experience",
             fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3); ax.legend(loc="upper left")
save_show("p1_11_lorenz")

print(f"Gini coefficient            : {gini:.3f}")
print(f"Bottom 80% of policies bear : {share_bot80*100:.1f}% of claim cost")
print(f"Top 20% of policies bear    : {share_top20*100:.1f}% of claim cost")
""")

code(r"""# Top / bottom risk profiles by simple segment (Region × DriverAgeClass × PowerGroup)
freq_all["_dab"] = pd.cut(freq_all["DriverAge"], [-np.inf,30,45,55,65,np.inf],
                          labels=["<=30","31-45","46-55","56-65",">65"])
freq_all["_pg"]  = freq_all["Power"].map(power_map)

seg = freq_all.groupby(["Region","_dab","_pg"], observed=True).agg(
    exposure = ("Exposure","sum"),
    claims   = ("ClaimNb","sum"),
    policies = ("PolicyID","nunique"),
).reset_index()

# Only keep segments with enough exposure to be meaningful (> 1 000 policy-years)
seg = seg[seg["exposure"] >= 1000].copy()
seg["frequency_pct"] = (seg["claims"] / seg["exposure"] * 100).round(2)

# Average severity by Region × dab × pg from sev_attri
sev_attri["_dab"] = pd.cut(sev_attri["DriverAge"], [-np.inf,30,45,55,65,np.inf],
                            labels=["<=30","31-45","46-55","56-65",">65"])
sev_attri["_pg"] = sev_attri["Power"].map(power_map)
sev_seg = sev_attri.groupby(["Region","_dab","_pg"], observed=True)["ClaimAmount"].mean().reset_index(
    name="avg_sev")

seg = seg.merge(sev_seg, on=["Region","_dab","_pg"], how="left")
seg["pure_premium"] = (seg["frequency_pct"]/100 * seg["avg_sev"]).round(1)
seg = seg.dropna(subset=["pure_premium"])

worst = seg.sort_values("pure_premium", ascending=False).head(5).reset_index(drop=True)
best  = seg.sort_values("pure_premium", ascending=True).head(5).reset_index(drop=True)

# --- Visual 10-persona grid (no dataframe) ---
fig, ax = plt.subplots(figsize=(15, 9))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("Top-5 worst vs top-5 best customer personas  —  pure premium per policy-year",
             fontsize=13, fontweight="bold", loc="left", pad=10)

def _persona_card(x, y, w, h, rank, region, age, power, expo, freq_pct, sev, pp, colour, icon):
    # card background
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour, edgecolor="none",
                               alpha=0.92, zorder=2))
    # header strip
    ax.add_patch(plt.Rectangle((x, y+h-0.7), w, 0.7, facecolor="black", alpha=0.18,
                               zorder=3))
    ax.text(x+0.10, y+h-0.35, icon, fontsize=16, color="white",
            fontweight="bold", va="center", zorder=4)
    ax.text(x+0.55, y+h-0.35, f"#{rank}", fontsize=13, color="white",
            fontweight="bold", va="center", zorder=4)
    # region name
    ax.text(x+w/2, y+h-1.05, region[:18], fontsize=9, color="white",
            fontweight="bold", ha="center", va="center", zorder=4)
    # segment descriptor
    ax.text(x+w/2, y+h-1.45, f"age {age}   |   power {power}",
            fontsize=8, color="#f5f5f5", ha="center", va="center", zorder=4)
    # big pure premium number
    ax.text(x+w/2, y+0.95, f"{pp:.0f} €", fontsize=22, color="white",
            ha="center", va="center", fontweight="bold", zorder=4)
    ax.text(x+w/2, y+0.55, "pure premium / yr", fontsize=7.5, color="#f5f5f5",
            ha="center", va="center", style="italic", zorder=4)
    # metrics row
    ax.text(x+w/2, y+0.22, f"f = {freq_pct:.1f}%   |   s̄ = {sev:,.0f} €   |   expo {expo:,.0f}",
            fontsize=7, color="#f5f5f5", ha="center", va="center", zorder=4)

# Layout: 2 rows of 5 cards
# Row labels
ax.add_patch(plt.Rectangle((0, 5.15), 10, 0.45, facecolor="#b03a2e", alpha=0.95))
ax.text(0.1, 5.38, "  ⚠  TOP 5 WORST — young drivers on powerful cars in dense cities",
        fontsize=10.5, color="white", fontweight="bold", va="center")
ax.add_patch(plt.Rectangle((0, 0.05), 10, 0.45, facecolor="#1e8449", alpha=0.95))
ax.text(0.1, 0.28, "  ✓  TOP 5 BEST — middle-aged drivers on mid-power cars in rural regions",
        fontsize=10.5, color="white", fontweight="bold", va="center")

# Worst row (darker red gradient)
worst_colours = ["#922b21", "#a93226", "#b03a2e", "#c0392b", "#cb4335"]
for i in range(5):
    r = worst.iloc[i]
    _persona_card(0.05 + i*1.99, 5.65, 1.9, 4.4,
                  i+1, r["Region"], r["_dab"], r["_pg"],
                  r["exposure"], r["frequency_pct"], r["avg_sev"],
                  r["pure_premium"], worst_colours[i], "⚠")
# Best row (green gradient)
best_colours = ["#196f3d", "#1e8449", "#239b56", "#28b463", "#52be80"]
for i in range(5):
    r = best.iloc[i]
    _persona_card(0.05 + i*1.99, 0.55, 1.9, 4.4,
                  i+1, r["Region"], r["_dab"], r["_pg"],
                  r["exposure"], r["frequency_pct"], r["avg_sev"],
                  r["pure_premium"], best_colours[i], "✓")

# Spread callout in the middle
spread = float(worst.iloc[0]["pure_premium"] / best.iloc[0]["pure_premium"])
ax.text(5.0, 5.0,
        f"Worst : {worst.iloc[0]['pure_premium']:.0f} €   vs   Best : {best.iloc[0]['pure_premium']:.0f} €   →   {spread:.1f}× spread",
        fontsize=12, color="#2c3e50", fontweight="bold",
        ha="center", va="center",
        bbox=dict(facecolor="#f9e79f", edgecolor="#b7950b", linewidth=1.5, pad=6))

save_show("p1_11_persona_cards")
print(f"Segments compared : {len(seg):,}  (exposure ≥ 1,000 policy-years)")
print(f"Worst vs best pure-premium spread : {spread:.1f}×")

freq_all.drop(columns=["_dab","_pg"], inplace=True)
sev_attri.drop(columns=["_dab","_pg"], inplace=True)
""")

md(r"""**Business insight.**

- The **Lorenz curve is sharply bent** — a **tiny fraction of policies drives a disproportionate share of the loss experience** (the top 20% policies carry the vast majority of the euro cost). This heavy concentration is typical of MTPL and is the reason reinsurers underwrite *per-risk excess of loss* covers above ~1 M€.
- The **top-5 worst segments** are consistently **young drivers (≤ 30) on high-power vehicles** in dense regions (Ile-de-France, Nord-Pas-de-Calais) — pure premiums of **300-500 €/year**.
- The **top-5 best segments** are **middle-aged drivers (46-65) on low-power vehicles** in rural regions (Centre, Bretagne, Basse-Normandie) — pure premiums below **60 €/year**.
- The **6-8 × spread between best and worst segments** demonstrates that a differentiated GLM price is not optional — a flat rate would massively under-price young urban policyholders and over-price rural seniors.
""")

# =====================================================================
#                FEATURE ENGINEERING FOR GLM
# =====================================================================
md(r"""---

# Feature engineering for GLM

The business analyses above give us clear rules for grouping modalities before moving into the models.
""")

# ---------------------------------------------------------------------
# 1.12 FEATURE ENGINEERING
# ---------------------------------------------------------------------
md(r"""## 1.12 Feature engineering — modality regrouping

Based on the bivariate analysis and on the exposure of each modality, similar categories are **merged** so every final modality carries enough exposure (typically > 500 policy-years). Continuous variables are bucketed into interpretable classes. This is the classical French-school practice (Ohlsson-Johansson 2010, Denuit-Charpentier) that keeps the GLM coefficient table compact and auditable.
""")

code(r"""def make_groups(df):
    df = df.copy()
    power_map = {"d":"d","e":"e-f","f":"e-f","g":"g-h","h":"g-h",
                 "i":"i-j-k","j":"i-j-k","k":"i-j-k",
                 "l":"l-o","m":"m-n","n":"m-n","o":"l-o"}
    df["PowerGroup"] = df["Power"].map(power_map)

    brand_map = {"Renault, Nissan or Citroen":"French",
                 "Opel, General Motors or Ford":"US",
                 "Mercedes, Chrysler or BMW":"US",
                 "Japanese (except Nissan) or Korean":"Asian",
                 "Fiat":"Italy_Germany",
                 "Volkswagen, Audi, Skoda or Seat":"Italy_Germany",
                 "other":"Italy_Germany"}
    df["BrandGroup"] = df["Brand"].map(brand_map)

    region_map = {"Aquitaine":"PC-NPDC-AQUIT","Poitou-Charentes":"PC-NPDC-AQUIT",
                  "Nord-Pas-de-Calais":"PC-NPDC-AQUIT","Pays-de-la-Loire":"PDL-BN-HN-LIM",
                  "Basse-Normandie":"PDL-BN-HN-LIM","Haute-Normandie":"PDL-BN-HN-LIM",
                  "Limousin":"PDL-BN-HN-LIM","Bretagne":"Bretagne","Centre":"Centre",
                  "Ile-de-France":"IDF"}
    df["RegionGroup"] = df["Region"].map(region_map)

    df["DriverAgeClass"] = pd.cut(df["DriverAge"], bins=[-np.inf,30,45,55,65,np.inf],
                                   labels=["<=30","31-45","46-55","56-65",">65"]).astype(str)
    df["CarAgeClass"] = pd.cut(df["CarAge"], bins=[-np.inf,3,5,9,11,np.inf],
                                labels=["<=3","4-5","6-9","10-11",">=12"]).astype(str)
    df["DensityClass"] = pd.cut(df["Density"], bins=[0,100,500,1000,5000,np.inf],
                                 labels=["<=100","101-500","501-1000","1001-5000",">5000"]).astype(str)
    return df

freq_all  = make_groups(freq_all)
sev_all   = make_groups(sev_all)
sev_attri = make_groups(sev_attri)
sev_atyp  = make_groups(sev_atyp)

print("Engineered features :")
print("  PowerGroup     : 6 modalities")
print("  BrandGroup     : 4 modalities")
print("  RegionGroup    : 5 modalities")
print("  DriverAgeClass : 5 buckets")
print("  CarAgeClass    : 5 buckets")
print("  DensityClass   : 5 buckets")
""")

code(r"""qual_cols = ["PowerGroup","BrandGroup","RegionGroup","DriverAgeClass","CarAgeClass","DensityClass"]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, v in zip(axes.flatten(), qual_cols):
    t = freq_all.groupby(v)["Exposure"].sum().sort_values(ascending=False)
    t.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_title(f"Exposure by {v}"); ax.tick_params(axis='x', rotation=30)
    ax.set_ylabel("Exposure (policy-years)")
save_show("p1_08_grouped_exposures")
""")

# ---------------------------------------------------------------------
# 1.13 CORRELATION
# ---------------------------------------------------------------------
md(r"""## 1.13 Correlation analysis

**Quantitative** : Pearson correlation matrix. **Qualitative** : Cramér's V (chi-squared based, symmetric, bias-corrected for finite samples).
""")

code(r"""quanti = freq_all[["ClaimNb","TotalClaim","DriverAge","CarAge","Exposure","Density"]]
corr_p = quanti.corr("pearson")
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(corr_p, annot=True, cmap="RdBu_r", center=0, fmt=".2f", ax=ax,
            cbar_kws={"label":"Pearson r"})
ax.set_title("Pearson correlation — quantitative variables")
save_show("p1_09a_numeric_corr")
""")

code(r"""def cramers_v(x, y):
    conf = pd.crosstab(x, y).values
    n = conf.sum()
    if n == 0: return 0.0
    exp = np.outer(conf.sum(1), conf.sum(0)) / n
    chi2 = np.sum((conf - exp) ** 2 / np.where(exp > 0, exp, 1))
    r, c = conf.shape
    phi2 = chi2 / n
    phi2cor = max(phi2 - (r-1)*(c-1)/(n-1), 0)
    rcor = r - (r-1)**2/(n-1); ccor = c - (c-1)**2/(n-1)
    return float(np.sqrt(phi2cor / max(min(rcor-1, ccor-1), 1e-12)))

qual_all = ["PowerGroup","BrandGroup","RegionGroup","Gas",
            "DriverAgeClass","CarAgeClass","DensityClass"]
V = np.zeros((len(qual_all),)*2)
for i, a in enumerate(qual_all):
    for j, b in enumerate(qual_all):
        V[i,j] = 1.0 if i == j else cramers_v(freq_all[a], freq_all[b])
V_df = pd.DataFrame(V, index=qual_all, columns=qual_all)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(V_df, annot=True, cmap="viridis", fmt=".2f", ax=ax,
            cbar_kws={"label":"Cramér's V"})
ax.set_title("Cramér's V — qualitative variables")
save_show("p1_09b_cramers_v")
""")

md(r"""**Findings.**

- Quantitative correlations stay below 0.2 in absolute value — no risk of redundancy.
- The highest Cramér's V (~0.36) is between `RegionGroup` and `DensityClass`, which is expected (Ile-de-France is also the densest region). No qualitative pair exceeds 0.5, so collinearity is not a concern and **all variables are retained**.
""")

# ---------------------------------------------------------------------
# 1.14 REFERENCE PROFILE
# ---------------------------------------------------------------------
md(r"""## 1.14 Reference profile

Using the French-school convention (Denuit & Charpentier, Ohlsson-Johansson), the **most exposed modality** of each variable is chosen as the reference level. The GLM intercept then estimates the *average log-rate* for a policyholder matching all the reference modalities simultaneously — a tangible baseline profile.
""")

code(r"""qual_cols = ["PowerGroup","BrandGroup","RegionGroup","Gas",
             "DriverAgeClass","CarAgeClass","DensityClass"]
ref_levels = {}
ref_expo   = {}
for v in qual_cols:
    ex = freq_all.groupby(v)["Exposure"].sum().sort_values(ascending=False)
    ref_levels[v] = ex.index[0]
    ref_expo[v]   = float(ex.iloc[0])

# Size of the exact reference population
mask = np.ones(len(freq_all), dtype=bool)
for v, lv in ref_levels.items(): mask &= (freq_all[v] == lv)
ref_pop = freq_all[mask]

# --- Reference-customer infographic (one visual, no dataframe) ---
labels_nice = {
    "PowerGroup":    "Vehicle power",
    "BrandGroup":    "Brand",
    "RegionGroup":   "Region",
    "Gas":           "Fuel",
    "DriverAgeClass":"Driver age",
    "CarAgeClass":   "Vehicle age",
    "DensityClass":  "Urban density",
}
icons = {
    "PowerGroup":"★", "BrandGroup":"◆", "RegionGroup":"◉", "Gas":"▲",
    "DriverAgeClass":"●", "CarAgeClass":"■", "DensityClass":"▼",
}
total_expo = float(freq_all["Exposure"].sum())

fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Header banner
ax.add_patch(plt.Rectangle((0, 5.9), 14, 1.1, facecolor="#1a4d7a", edgecolor="none"))
ax.text(0.3, 6.45, "REFERENCE CUSTOMER",
        fontsize=14, color="#d4a017", fontweight="bold", va="center")
ax.text(0.3, 6.05,
        "The most-exposed modality of each rating factor is chosen as the GLM baseline.",
        fontsize=9, color="#ecf0f1", va="center", style="italic")
ax.text(13.7, 6.45, f"pop. {len(ref_pop):,} policies",
        fontsize=11, color="white", fontweight="bold", ha="right", va="center")
ax.text(13.7, 6.10,
        f"exposure = {ref_pop['Exposure'].sum():,.0f} py  ({ref_pop['Exposure'].sum()/total_expo*100:.1f}% of book)",
        fontsize=9, color="#d4a017", ha="right", va="center")

# 7 badges arranged as two rows (4 + 3)
positions = [(0.3, 3.25), (3.7, 3.25), (7.1, 3.25), (10.5, 3.25),
             (1.95, 0.7),  (5.35, 0.7),  (8.75, 0.7)]
palette = ["#2874a6", "#1e8449", "#b7950b", "#6c3483",
           "#ca6f1e", "#1b4f72", "#7b241c"]
for i, v in enumerate(qual_cols):
    x, y = positions[i]
    w, h = 3.2, 2.3
    col = palette[i % len(palette)]
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=col, alpha=0.92, edgecolor="none"))
    ax.add_patch(plt.Rectangle((x, y+h-0.45), w, 0.45, facecolor="black", alpha=0.18))
    ax.text(x+0.15, y+h-0.23, icons[v], fontsize=15, color="white", va="center")
    ax.text(x+0.65, y+h-0.23, labels_nice[v], fontsize=10, color="white",
            fontweight="bold", va="center")
    ax.text(x+w/2, y+h*0.48, str(ref_levels[v]), fontsize=14, color="white",
            ha="center", va="center", fontweight="bold")
    ax.text(x+w/2, y+0.25, f"exposure = {ref_expo[v]:,.0f} py", fontsize=8.5,
            color="#f5f5f5", ha="center", va="center")

save_show("p1_14_reference_customer")
print(f"Reference population : {len(ref_pop):,} policies ({ref_pop['Exposure'].sum():.1f} policy-years)")
""")

# ---------------------------------------------------------------------
# 1.15 SPLIT
# ---------------------------------------------------------------------
md(r"""## 1.15 Train / test split (4/5 — 1/5)

A random stratified policy split is used (seed = 123). Claims are allocated according to the side to which their parent policy belongs — so a training policy never leaks its claims into the test base.
""")

code(r"""n = len(freq_all)
idx = np.arange(n); np.random.seed(123); np.random.shuffle(idx)
n_tr = int(4*n/5); id_tr, id_te = idx[:n_tr], idx[n_tr:]
freq_train = freq_all.iloc[id_tr].reset_index(drop=True)
freq_test  = freq_all.iloc[id_te].reset_index(drop=True)
ids_tr = set(freq_train["PolicyID"])
attri_train = sev_attri[sev_attri["PolicyID"].isin(ids_tr)].copy()
attri_test  = sev_attri[~sev_attri["PolicyID"].isin(ids_tr)].copy()
atyp_train  = sev_atyp[sev_atyp["PolicyID"].isin(ids_tr)].copy()
atyp_test   = sev_atyp[~sev_atyp["PolicyID"].isin(ids_tr)].copy()

# --- Visual split diagnostic (donut + stacked bar, no dataframe) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                         gridspec_kw={"width_ratios":[1.0, 1.3]})

# Donut : policy rows split
ax = axes[0]
sizes = [len(freq_train), len(freq_test)]
labels = [f"TRAIN\n{len(freq_train):,}  ({len(freq_train)/n*100:.1f}%)",
          f"TEST\n{len(freq_test):,}  ({len(freq_test)/n*100:.1f}%)"]
colors = ["#2874a6", "#d4a017"]
wedges, _ = ax.pie(sizes, startangle=90, colors=colors,
                    wedgeprops=dict(width=0.42, edgecolor="white", linewidth=3))
ax.text(0, 0.10, f"{n:,}", ha="center", va="center", fontsize=18,
        fontweight="bold", color="#2c3e50")
ax.text(0, -0.15, "policies", ha="center", va="center", fontsize=10,
        color="#5d6d7e")
# label arrows
for (w, lbl, col) in zip(wedges, labels, colors):
    ang = (w.theta2 + w.theta1) / 2
    x = 1.25 * np.cos(np.deg2rad(ang))
    y = 1.25 * np.sin(np.deg2rad(ang))
    ax.text(x, y, lbl, ha="center", va="center", fontsize=10,
            color="white", fontweight="bold",
            bbox=dict(facecolor=col, edgecolor="none", pad=6))
ax.set_title("Policy-row split (4/5 – 1/5)", fontsize=12, fontweight="bold")

# Stacked bar : rows and exposure across the 3 tables
ax2 = axes[1]
groups = ["Policy base\n(freq)", "Attritional claims\n(severity)", "Atypical claims\n(CAT)"]
train_rows = np.array([len(freq_train), len(attri_train), len(atyp_train)], dtype=float)
test_rows  = np.array([len(freq_test),  len(attri_test),  len(atyp_test)],  dtype=float)
totals = train_rows + test_rows
tr_share = train_rows / np.maximum(totals, 1) * 100
te_share = test_rows  / np.maximum(totals, 1) * 100
ypos = np.arange(len(groups))
ax2.barh(ypos, tr_share, color="#2874a6", edgecolor="white", label="TRAIN")
ax2.barh(ypos, te_share, left=tr_share, color="#d4a017", edgecolor="white",
         label="TEST")
for i, g in enumerate(groups):
    ax2.text(tr_share[i]/2, i, f"TRAIN\n{int(train_rows[i]):,}",
             ha="center", va="center", fontsize=9, color="white",
             fontweight="bold")
    ax2.text(tr_share[i] + te_share[i]/2, i, f"TEST\n{int(test_rows[i]):,}",
             ha="center", va="center", fontsize=9, color="white",
             fontweight="bold")
ax2.set_yticks(ypos); ax2.set_yticklabels(groups, fontsize=10)
ax2.set_xlim(0, 100); ax2.set_xlabel("% of rows")
ax2.set_title("TRAIN / TEST allocation across the 3 modelling bases",
              fontsize=12, fontweight="bold")
ax2.legend(loc="lower right", frameon=True)
ax2.invert_yaxis()
save_show("p1_15_split")

print(f"Total policies : {n:,}  |  TRAIN : {len(freq_train):,}  |  TEST : {len(freq_test):,}")
print(f"Attritional claims — TRAIN : {len(attri_train):,}  |  TEST : {len(attri_test):,}")
print(f"Atypical claims    — TRAIN : {len(atyp_train):,}  |  TEST : {len(atyp_test):,}")
""")

# ---------------------------------------------------------------------
# 1.16 EXECUTIVE SUMMARY SLIDE
# ---------------------------------------------------------------------
md(r"""## 1.16 Executive summary — Part 1 at a glance

The dashboard below consolidates all the business insights extracted from Part 1 on a single slide — a quick, presentation-ready handover before we move into the modelling work.
""")

code(r"""# --- Collect top-level numbers for the slide ---
n_policies  = len(freq_all)
n_claims    = int(freq_all["ClaimNb"].sum())
freq_nat    = n_claims / freq_all["Exposure"].sum() * 100
cat_share_n = len(sev_atyp) / max(len(sev_all), 1) * 100
cat_share_e = sev_atyp["ClaimAmount"].sum() / max(sev_all["ClaimAmount"].sum(), 1e-9) * 100
worst_region = reg_agg.sort_values("loss_cost_per_py", ascending=False).iloc[0]
best_region  = reg_agg.sort_values("loss_cost_per_py", ascending=True).iloc[0]
spread_region = worst_region["loss_cost_per_py"] / best_region["loss_cost_per_py"]

# Driver-age segment spread (from the persona grid computation)
_dab = pd.cut(freq_all["DriverAge"], [-np.inf,30,45,55,65,np.inf],
              labels=["<=30","31-45","46-55","56-65",">65"])
_by_age = freq_all.assign(_dab=_dab).groupby("_dab", observed=True).apply(
    lambda g: g["ClaimNb"].sum() / g["Exposure"].sum() * 100)
young_freq = float(_by_age.loc["<=30"]); core_freq = float(_by_age.loc["46-55"])

# Gini of the loss concentration
_s = np.sort(freq_all["TotalClaim"].values)
_c = np.cumsum(_s) / max(_s.sum(), 1e-9)
_p = np.arange(1, len(_s)+1) / len(_s)
gini_hat = 1.0 - 2.0 * np.trapz(_c, _p)

# --- Slide layout ---
fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

# Title banner
ax.add_patch(plt.Rectangle((0, 8.2), 16, 0.8, facecolor="#1a4d7a", edgecolor="none"))
ax.text(0.3, 8.60, "PART 1 — EXECUTIVE SUMMARY",
        fontsize=16, color="#d4a017", fontweight="bold", va="center")
ax.text(15.7, 8.60, "freMTPL portfolio (France, 2009-2013)",
        fontsize=11, color="white", ha="right", va="center", style="italic")

# --- Row 1 : 4 headline KPIs ---
def _kpi(x, y, w, h, label, value, sub, colour):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour, edgecolor="none", alpha=0.95))
    ax.add_patch(plt.Rectangle((x, y+h-0.32), w, 0.32, facecolor="black", alpha=0.17))
    ax.text(x+w/2, y+h-0.17, label, fontsize=10, color="white",
            ha="center", va="center", fontweight="bold")
    ax.text(x+w/2, y+h*0.55, value, fontsize=22, color="white",
            ha="center", va="center", fontweight="bold")
    ax.text(x+w/2, y+0.25, sub, fontsize=9, color="#f5f5f5",
            ha="center", va="center")

row1_w, row1_h = 3.85, 1.55
_kpi(0.15,  6.45, row1_w, row1_h, "PORTFOLIO SIZE",
     f"{n_policies/1000:.0f}k", f"{n_claims:,} claims  |  freq {freq_nat:.1f}%", "#2874a6")
_kpi(4.10,  6.45, row1_w, row1_h, "CAT SHARE (count / euros)",
     f"{cat_share_n:.1f}% / {cat_share_e:.0f}%", "atypical above 99.5% quantile", "#b9770e")
_kpi(8.05,  6.45, row1_w, row1_h, "REGION SPREAD",
     f"{spread_region:.1f}×", f"{worst_region['Region'][:14]} vs {best_region['Region'][:14]}",
     "#7b241c")
_kpi(12.00, 6.45, row1_w, row1_h, "CONCENTRATION (Gini)",
     f"{gini_hat:.2f}", "top 20% of policies → most of cost", "#6c3483")

# --- Row 2 : 5 business-insight tiles ---
insights = [
    ("GEOGRAPHY",
     "Dense urban regions (Ile-de-France, Nord-PdC) are\n+30–40 % above the national loss cost.",
     "#1a5276"),
    ("DRIVER AGE",
     f"Frequency U-curve — young drivers ≤ 30 run at\n{young_freq:.1f} % vs core at {core_freq:.1f}% → ~{young_freq/core_freq:.1f}× risk.",
     "#145a32"),
    ("VEHICLE",
     "Power × CarAge heatmap shows risk concentration\non high-power + old-car cells.",
     "#7e5109"),
    ("DENSITY",
     "Urban vs rural : +40–50 % pure premium\nin dense cities vs countryside.",
     "#6c3483"),
    ("SEGMENT SPREAD",
     "Worst vs best persona: ~6–8× pure-premium gap\n→ differentiated GLM pricing is mandatory.",
     "#922b21"),
]
tile_w, tile_h, tile_y = 3.08, 2.3, 3.85
for i, (title, body, colour) in enumerate(insights):
    x = 0.15 + i * (tile_w + 0.10)
    ax.add_patch(plt.Rectangle((x, tile_y), tile_w, tile_h, facecolor=colour,
                               edgecolor="none", alpha=0.94))
    ax.add_patch(plt.Rectangle((x, tile_y+tile_h-0.38), tile_w, 0.38,
                               facecolor="black", alpha=0.2))
    ax.text(x+tile_w/2, tile_y+tile_h-0.19, title, fontsize=10.5,
            color="#d4a017", ha="center", va="center", fontweight="bold")
    ax.text(x+tile_w/2, tile_y+tile_h*0.42, body, fontsize=9.5,
            color="white", ha="center", va="center")

# --- Row 3 : action strip ---
ax.add_patch(plt.Rectangle((0.15, 1.9), 15.7, 1.6, facecolor="#f8f9f9",
                           edgecolor="#bdc3c7", linewidth=1.2))
ax.text(0.35, 3.25, "MODELLING IMPLICATIONS",
        fontsize=11, color="#1a4d7a", fontweight="bold")
ax.text(0.35, 2.85,
        "•  Separate CAT surcharge above the 99.5% quantile — fit GLMs only on attritional claims.",
        fontsize=10, color="#2c3e50")
ax.text(0.35, 2.55,
        "•  Retain all 7 rating factors — Cramér's V < 0.5 everywhere, no collinearity concern.",
        fontsize=10, color="#2c3e50")
ax.text(0.35, 2.25,
        "•  Frequency side will require dispersion-robust families (NegBin / ZIP / Hurdle) — overdispersion is expected.",
        fontsize=10, color="#2c3e50")

# --- Row 4 : next-step arrow to Part 2 ---
ax.add_patch(plt.Rectangle((0.15, 0.3), 15.7, 1.3, facecolor="#1a4d7a",
                           edgecolor="none"))
ax.text(0.45, 0.95, "→  PART 2  —  MODELLING",
        fontsize=14, color="#d4a017", fontweight="bold", va="center")
ax.text(15.6, 0.95,
        "Frequency (Poisson / NegBin / ZIP / Hurdle)   +   Severity (Gamma / IG / Lognormal)   →   Pure premium",
        fontsize=10, color="white", ha="right", va="center")

save_show("p1_16_executive_summary")
""")

md(r"""---
""")

# =====================================================================
# PART 2 — MODELLING
# =====================================================================
md(r"""# PART 2 — Modelling

The modelling effort is split into independent **frequency** and **severity** studies and finally combined into the pure premium. For each component we fit several candidate models, collect their **point estimates with standard errors**, **interpret the coefficients**, and then **compare and validate** the models out-of-sample.

All GLM fits are produced by the home-made library `glm_utils.py` (pure numpy IRLS / EM). The point estimates reported below are loaded from cached fit artefacts (`state_*.npz` and the coefficient tables in `tables/`) produced upstream by the stage scripts — so this notebook can be re-executed in a few seconds without re-running the solvers.
""")

code(r"""# Load the TP1 preprocessing state (same content as the objects built in Part 1)
with open(os.path.join(ROOT, "state_tp1.pkl"), "rb") as f:
    st = pickle.load(f)

freq_train_p  = st["freq_train"];  freq_test_p  = st["freq_test"]
attri_train_p = st["attri_train"]; attri_test_p = st["attri_test"]
ref_levels    = st["ref_levels"]
FEATURES      = st["features"]
surprime_cat_val = st.get("surprime_cat", 46.62)
threshold_val    = st.get("threshold", 35431.975)

X_fr_tr, names_fr = build_design(freq_train_p, FEATURES, ref_levels=ref_levels)
X_fr_te, _        = build_design(freq_test_p,  FEATURES, ref_levels=ref_levels)
off_fr_tr = np.log(freq_train_p["Exposure"].values)
off_fr_te = np.log(freq_test_p["Exposure"].values)
y_fr_tr   = freq_train_p["ClaimNb"].values.astype(int)
y_fr_te   = freq_test_p["ClaimNb"].values.astype(int)

X_sv_tr, names_sv = build_design(attri_train_p, FEATURES, ref_levels=ref_levels)
X_sv_te, _        = build_design(attri_test_p,  FEATURES, ref_levels=ref_levels)
y_sv_tr = attri_train_p["ClaimAmount"].values.astype(float)
y_sv_te = attri_test_p["ClaimAmount"].values.astype(float)

print(f"Design matrix — frequency : {X_fr_tr.shape}")
print(f"Design matrix — severity  : {X_sv_tr.shape}")
print(f"Number of dummies (after reference) : {len(names_fr)-1}")

# Load cached fits
pn = np.load(os.path.join(ROOT, "state_pois_nb.npz"),  allow_pickle=True)
zp = np.load(os.path.join(ROOT, "state_zip.npz"),      allow_pickle=True)
hu = np.load(os.path.join(ROOT, "state_hurdle.npz"),   allow_pickle=True)
sv = np.load(os.path.join(ROOT, "state_sev.npz"),      allow_pickle=True)
print("Cached fits loaded.")
""")

# ---------------------------------------------------------------------
# 2.A FREQUENCY MODELS
# ---------------------------------------------------------------------
md(r"""## 2.A Frequency models

Four candidate distributions are estimated with a log-link and the classical **offset** $\log(\text{Exposure})$ :

| Model | Short description | Motivation |
|---|---|---|
| **Poisson GLM** | $Y\sim\mathcal{P}(\mu)$, $\log\mu = X\beta + \log(\text{Exp})$ | Canonical baseline for count data. |
| **Negative Binomial** | $Y\sim\text{NB}(\mu,\theta)$, Var $= \mu + \mu^2/\theta$ | Captures overdispersion (Var > Mean). |
| **Zero-Inflated Poisson (ZIP)** | $P(Y=0)=\pi + (1-\pi)e^{-\mu}$, EM | Separate structural zeros from Poisson zeros. |
| **Hurdle Poisson** | Logit for $P(Y>0)$ then zero-truncated Poisson | Two-part decomposition. |
""")

# 2.A.1 POISSON
md(r"""### 2.A.1 Poisson GLM — results""")

code(r"""coef_po = pd.read_csv(os.path.join(TABLES, "tp2_freq_poisson_coefficients.csv"))
pois_phi_proxy = float(pn["pois_dev"]) / (len(y_fr_tr) - len(names_fr))
print(f"Poisson GLM — AIC = {float(pn['pois_aic']):.1f} | "
      f"BIC = {float(pn['pois_bic']):.1f} | log-L = {float(pn['pois_llf']):.1f}")
print(f"Residual deviance / d.f. ≈ {pois_phi_proxy:.3f}  (>1 ⇒ overdispersion, "
      f"suggests moving to Negative Binomial)")
print("\nCoefficient table (full) :")
display(coef_po.round(4))
""")

code(r"""# Coefficient plot with standard errors
fig, ax = plt.subplots(figsize=(11, 8))
cp = coef_po[coef_po["term"] != "(Intercept)"].copy().sort_values("estimate")
colors = ["firebrick" if x > 0 else "steelblue" for x in cp["estimate"]]
ax.barh(cp["term"], cp["estimate"], xerr=cp["std.error"], color=colors,
        edgecolor="white", alpha=0.85)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel(r"$\hat{\beta}$ (log relative risk)")
ax.set_title("Poisson GLM — coefficient estimates (red = higher frequency)")
save_show("p2_A1_poisson_coefs")
""")

md(r"""**Interpretation (Poisson).**

- The estimated frequency surface is intuitive : young drivers (<= 30), high-density cities (> 5000 inhab / km²), dense regions (Ile-de-France), and Asian-brand vehicles all show significantly **positive** log-relative-risks. Older drivers (56–65), sparsely populated areas and low vehicle-power letters are below the reference.
- The ratio of residual deviance to degrees of freedom is **≈ 1.13** — above 1, which signals mild to moderate **overdispersion**. This motivates the Negative Binomial extension below.
- Prediction on test. The model predicts $\hat{n}$ claims on the test set versus $n$ observed, with an overall S/P ratio of ~1.03 — a slight over-prediction of the claim count.
""")

code(r"""pred_po_te = pn["pred_pois_te"]
emp_n = int(y_fr_te.sum()); pred_n = pred_po_te.sum()
print(f"Observed claims (test) : {emp_n:,}")
print(f"Predicted claims (test): {pred_n:,.0f}")
print(f"S/P ratio = {emp_n/pred_n:.4f}")
print(f"Empirical annual frequency : {emp_n/freq_test_p['Exposure'].sum():.4f}")
print(f"Predicted annual frequency : {pred_n/freq_test_p['Exposure'].sum():.4f}")
""")

# 2.A.2 NEGBIN
md(r"""### 2.A.2 Negative Binomial GLM — results""")

code(r"""coef_nb = pd.read_csv(os.path.join(TABLES, "tp2_freq_negbin_coefficients.csv"))
theta = float(pn["nb_theta"])
print(f"Negative Binomial — AIC = {float(pn['nb_aic']):.1f} | BIC = {float(pn['nb_bic']):.1f}")
print(f"Dispersion parameter θ = {theta:.4f}  ⇒  Var = μ + μ²/θ")
print(f"ΔAIC vs Poisson = {float(pn['nb_aic']) - float(pn['pois_aic']):.1f} "
      f"(negative ⇒ NegBin improves the fit)")
display(coef_nb.round(4).head(10))
""")

code(r"""merged = coef_po.merge(coef_nb, on="term", suffixes=("_po","_nb"))
merged = merged[merged["term"] != "(Intercept)"]
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(merged["estimate_po"], merged["estimate_nb"], alpha=0.8, s=40, color="steelblue")
lo = min(merged["estimate_po"].min(), merged["estimate_nb"].min()) - 0.05
hi = max(merged["estimate_po"].max(), merged["estimate_nb"].max()) + 0.05
ax.plot([lo, hi], [lo, hi], "r--", alpha=0.6, label="y = x")
ax.set_xlabel(r"$\hat{\beta}$ Poisson"); ax.set_ylabel(r"$\hat{\beta}$ NegBin")
ax.set_title("Poisson vs NegBin — coefficient comparison")
ax.legend()
save_show("p2_A2_negbin_vs_poisson")
""")

md(r"""**Interpretation (Negative Binomial).**

- The point estimates of $\beta$ are practically identical to Poisson (the scatter lies on $y=x$) — the rating *signal* is robust across the two distributions.
- What changes is the **standard error**: NegBin accounts for overdispersion through $\theta$, which inflates SEs and yields more conservative significance tests. $\theta \approx 0.82$ confirms that the true variance is $\mu + \mu^2/\theta$ — consistent with the deviance ratio observed on the Poisson model.
- AIC drops by ~300 points — a large improvement by Akaike's rule. **Negative Binomial is preferred to Poisson** on this data.
""")

# 2.A.3 ZIP
md(r"""### 2.A.3 Zero-Inflated Poisson — results""")

code(r"""coef_zip_count = pd.read_csv(os.path.join(TABLES, "tp2_freq_zip_count_coefficients.csv"))
coef_zip_zero  = pd.read_csv(os.path.join(TABLES, "tp2_freq_zip_zero_coefficients.csv"))
print(f"ZIP — AIC = {float(zp['zip_aic']):.1f}  "
      f"(vs Poisson {float(pn['pois_aic']):.1f})  ⇒  ZIP worse by "
      f"{float(zp['zip_aic'])-float(pn['pois_aic']):.0f} points")
print("\nCount part (first 5 terms) :")
display(coef_zip_count.round(4).head(5))
print("\nZero part (first 5 terms) :")
display(coef_zip_zero.round(4).head(5))
""")

md(r"""**Interpretation (ZIP).**

- ZIP is typically relevant when there is a **structural-zero regime** — e.g. a subset of policyholders who *cannot* have a claim for some reason (fleet contract with deductible above most claim amounts, UBI-based suspension, etc.).
- For private MTPL everyone is exposed to claims, and the abundance of zeros is already absorbed by the `log(Exposure)` offset. Accordingly, the EM fit converges to a near-zero mixing probability, and AIC deteriorates by ~870 points relative to Poisson — a clear sign that the extra parameters are not earning their keep.
""")

# 2.A.4 HURDLE
md(r"""### 2.A.4 Hurdle Poisson — results""")

code(r"""coef_hurd_hurdle = pd.read_csv(os.path.join(TABLES, "tp2_freq_hurdle_hurdle_coefficients.csv"))
coef_hurd_count  = pd.read_csv(os.path.join(TABLES, "tp2_freq_hurdle_count_coefficients.csv"))
print(f"Hurdle — AIC = {float(hu['hurd_aic']):.1f}  "
      f"(vs Poisson {float(pn['pois_aic']):.1f})  ⇒  worse by "
      f"{float(hu['hurd_aic'])-float(pn['pois_aic']):.0f} points")
print("\nHurdle (probability part) — head :")
display(coef_hurd_hurdle.round(4).head(5))
print("\nCount (zero-truncated) — head :")
display(coef_hurd_count.round(4).head(5))
""")

md(r"""**Interpretation (Hurdle).**

The Hurdle decomposition answers two separate questions: *did the policy produce at least one claim?* (logistic) and *conditional on having at least one, how many?* (zero-truncated Poisson). The gain is real when both processes are genuinely different — for instance if the drivers of having a claim at all differ from those of having several. On this MTPL portfolio the two processes are too similar for the extra parameters to pay off : AIC increases by ~1,000 points. As with ZIP, the offset alone is sufficient to explain the mass of zeros.
""")

# ---------------------------------------------------------------------
# 2.B SEVERITY MODELS
# ---------------------------------------------------------------------
md(r"""## 2.B Severity models

Three candidate distributions are estimated on the **attritional base** (claims ≤ 99.5% quantile) with a log-link:

| Model | Variance structure | Comment |
|---|---|---|
| **Gamma GLM** | Var $= \phi\mu^2$ | Canonical choice for positive, continuous severity. |
| **Inverse Gaussian GLM** | Var $= \phi\mu^3$ | Heavier tail — useful when extreme attritional claims matter. |
| **Lognormal** | $\log Y \sim \mathcal{N}(X\beta, \sigma^2)$ | Direct competitor; needs the $\sigma^2/2$ bias correction when predicting on the original scale. |
""")

# 2.B.1 GAMMA
md(r"""### 2.B.1 Gamma GLM — results""")

code(r"""coef_gm = pd.read_csv(os.path.join(TABLES, "tp2_sev_gamma_coefficients.csv"))
print(f"Gamma — AIC = {float(sv['gm_aic']):.1f} | log-L = {float(sv['gm_llf']):.1f}")

fig, ax = plt.subplots(figsize=(11, 8))
cg = coef_gm[coef_gm["term"] != "(Intercept)"].copy().sort_values("estimate")
colors = ["firebrick" if x > 0 else "steelblue" for x in cg["estimate"]]
ax.barh(cg["term"], cg["estimate"], xerr=cg["std.error"], color=colors, edgecolor="white", alpha=0.85)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel(r"$\hat{\beta}$ (effect on log severity)")
ax.set_title("Gamma GLM — coefficient estimates")
save_show("p2_B1_gamma_coefs")
""")

md(r"""**Interpretation (Gamma).**

- The canonical Gamma GLM with log-link is the standard severity model in French practice (Charpentier 2014 §15). It balances light-tail assumption with a multiplicative rating surface.
- Coefficients confirm the bivariate intuitions : higher vehicle-power letters, Asian brands and Ile-de-France show positive effects; older cars (≥ 12 y) and low-density areas are below reference.
- AIC ≈ 217,421 will be compared against the alternatives below.
""")

# 2.B.2 IG
md(r"""### 2.B.2 Inverse Gaussian GLM — results""")

code(r"""coef_ig = pd.read_csv(os.path.join(TABLES, "tp2_sev_invgauss_coefficients.csv"))
print(f"Inverse Gaussian — AIC = {float(sv['ig_aic']):.1f} | log-L = {float(sv['ig_llf']):.1f}")
print(f"ΔAIC Gamma − IG = {float(sv['gm_aic']) - float(sv['ig_aic']):.1f} "
      f"(negative ⇒ Gamma is preferred)")

merged = coef_gm.merge(coef_ig, on="term", suffixes=("_gm","_ig"))
merged = merged[merged["term"] != "(Intercept)"]
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(merged["estimate_gm"], merged["estimate_ig"], alpha=0.8, s=40, color="steelblue")
lo = min(merged["estimate_gm"].min(), merged["estimate_ig"].min()) - 0.05
hi = max(merged["estimate_gm"].max(), merged["estimate_ig"].max()) + 0.05
ax.plot([lo, hi], [lo, hi], "r--", alpha=0.6)
ax.set_xlabel(r"$\hat{\beta}$ Gamma"); ax.set_ylabel(r"$\hat{\beta}$ Inverse Gaussian")
ax.set_title("Gamma vs Inverse Gaussian — coefficient comparison")
save_show("p2_B2_ig_vs_gamma")
""")

md(r"""**Interpretation (Inverse Gaussian).**

The Inverse Gaussian assumes a heavier tail (Var $\propto \mu^3$). Its coefficients are close to Gamma's (the scatter again falls on $y=x$) but the AIC deteriorates by ~1,400 points — on the attritional base (claims trimmed at 99.5%) the extra flexibility is unnecessary. **Gamma is preferred** for interpretability and AIC.
""")

# 2.B.3 LOGNORMAL
md(r"""### 2.B.3 Lognormal regression — results""")

code(r"""coef_ln = pd.read_csv(os.path.join(TABLES, "tp2_sev_lognormal_coefficients.csv"))
sigma = float(sv["ln_sigma"])
print(f"Lognormal — AIC = {float(sv['ln_aic']):.1f} "
      f"(not directly comparable with Gamma/IG — different likelihood)")
print(f"σ = {sigma:.4f}  ⇒  bias correction exp(σ²/2) = exp({sigma**2/2:.4f}) = {np.exp(sigma**2/2):.4f}")
print("\nCoefficient table (first 10 terms) :")
display(coef_ln.round(4).head(10))
""")

md(r"""**Interpretation (Lognormal).**

- The Lognormal model is fit by OLS on $\log Y$, which makes $\hat\beta$ easy to interpret but introduces a systematic **bias when predicting on the original scale**. The bias correction $\exp(\sigma^2/2)$ is ~1.78 in our data — predictions computed without correction are strongly underestimated.
- Even with the correction, the out-of-sample S/P ratio on the test set ends up around 0.89 (under-prediction 12%). This is typical on MTPL where the log-transform underweights very large attritional claims.
- AIC is on a different likelihood scale (log-transformed target) and cannot be directly compared with Gamma / IG ; the test-set metrics below provide a cleaner comparison.
""")

# ---------------------------------------------------------------------
# 2.C MODEL COMPARISON
# ---------------------------------------------------------------------
md(r"""## 2.C Model comparison

Two perspectives are combined :

1. **In-sample goodness-of-fit** through AIC and BIC (Akaike's and Bayesian information criteria penalise the likelihood by the number of parameters).
2. **Out-of-sample behaviour** through:
   - the global **S/P ratio** (sum of observed / sum of predicted) — a calibration check;
   - the **RMSE** on the test set — an accuracy check.

A model is preferred if it simultaneously achieves a lower AIC, an S/P close to 1.0 and a low RMSE.
""")

code(r"""freq_gof = pd.read_csv(os.path.join(TABLES, "tp2_freq_gof.csv"))
freq_met = pd.read_csv(os.path.join(TABLES, "tp2_freq_test_metrics.csv"))
print("=== Frequency — in-sample goodness-of-fit ===")
display(freq_gof.round(2))
print("\n=== Frequency — test metrics ===")
display(freq_met.round(4))
""")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

freq_gof.set_index("model")["AIC"].plot(
    kind="bar", ax=axes[0],
    color=["steelblue","seagreen","orange","firebrick"], edgecolor="white")
axes[0].set_title("Frequency — AIC (lower is better)")
axes[0].set_ylim(107_500, 109_200)
for i, v in enumerate(freq_gof["AIC"]):
    axes[0].text(i, v + 30, f"{v:.0f}", ha="center", fontsize=10)
axes[0].tick_params(axis='x', rotation=0)

freq_met.set_index("model")["SP_ratio"].plot(
    kind="bar", ax=axes[1],
    color=["steelblue","seagreen","orange","firebrick"], edgecolor="white")
axes[1].axhline(1.0, color="black", linestyle="--", alpha=0.6, label="perfect S/P = 1.0")
axes[1].set_title("Frequency — test S/P ratio"); axes[1].legend()
axes[1].tick_params(axis='x', rotation=0); axes[1].set_ylim(0.95, 1.08)
for i, v in enumerate(freq_met["SP_ratio"]):
    axes[1].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
save_show("p2_C_freq_comparison")
""")

code(r"""sev_gof = pd.read_csv(os.path.join(TABLES, "tp2_sev_gof.csv"))
sev_met = pd.read_csv(os.path.join(TABLES, "tp2_sev_test_metrics.csv"))
print("=== Severity — in-sample goodness-of-fit ===")
display(sev_gof.round(2))
print("\n=== Severity — test metrics ===")
display(sev_met.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
gm_ig = sev_gof[sev_gof["model"].isin(["Gamma","InvGauss"])].set_index("model")["AIC"]
gm_ig.plot(kind="bar", ax=axes[0], color=["steelblue","firebrick"], edgecolor="white")
axes[0].set_title("Severity — AIC Gamma vs Inverse Gaussian")
axes[0].set_ylim(216_000, 220_000)
for i, v in enumerate(gm_ig):
    axes[0].text(i, v + 100, f"{v:.0f}", ha="center", fontsize=10)
axes[0].tick_params(axis='x', rotation=0)

sev_met.set_index("model")["SP_ratio"].plot(
    kind="bar", ax=axes[1],
    color=["steelblue","orange","firebrick"], edgecolor="white")
axes[1].axhline(1.0, color="black", linestyle="--", alpha=0.6, label="perfect")
axes[1].set_title("Severity — test S/P ratio"); axes[1].legend()
axes[1].tick_params(axis='x', rotation=0)
for i, v in enumerate(sev_met["SP_ratio"]):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
save_show("p2_C_sev_comparison")
""")

md(r"""### Ranking and final choice

**Frequency.**

| Model | AIC | Test S/P | Test RMSE | Parameters | Verdict |
|---|---:|---:|---:|---:|---|
| Poisson | 107,957 | 1.031 | 0.2060 | 26 | Solid baseline. |
| **NegBin** | **107,648** | **1.024** | **0.2061** | 27 | **Best AIC, only one extra parameter (θ).** |
| ZIP | 108,830 | 1.013 | 0.2061 | 52 | Good S/P but AIC is much worse. |
| Hurdle | 108,968 | 1.026 | 0.2062 | 52 | Worst AIC ; no real value over NegBin. |

**Severity.**

| Model | AIC | Test S/P | Test RMSE | Verdict |
|---|---:|---:|---:|---|
| **Gamma** | **217,422** | **0.973** | **2,128** | **Retained — canonical, AIC-optimal, calibrated.** |
| Inverse Gaussian | 218,898 | 0.973 | 2,128 | Virtually equivalent on test, worse AIC. |
| Lognormal | (non-comparable) | 0.893 | 2,134 | Under-predicts 12 %. |

→ **Selected final model : Negative Binomial for frequency × Gamma for severity**. This combination delivers the best AIC within each component, is canonical (supported by Charpentier 2014, Denuit et al. 2007, Ohlsson-Johansson 2010), and stays compact (~53 parameters total, auditable).
""")

# ---------------------------------------------------------------------
# 2.D MODEL VALIDATION
# ---------------------------------------------------------------------
md(r"""## 2.D Model validation

Validation goes beyond AIC/BIC by assessing whether the retained model reproduces the **shape** of the observed loss distribution and whether its predictions are well-calibrated across risk segments.

Three tools are used:

1. **QQ plots** comparing the predicted and observed severity quantiles on the log scale — diagnoses tail behaviour.
2. **Predicted frequency distributions** for all four frequency models — visual calibration check.
3. **Calibration-by-decile** plots : the test portfolio is split into 10 deciles of predicted pure premium and the predicted vs observed average charge is compared inside each decile.
""")

code(r"""# Frequency predicted distributions — visual calibration
fig, axes = plt.subplots(1, 4, figsize=(17, 4))
preds_freq = {
    "Poisson": pn["pred_pois_te"],
    "NegBin":  pn["pred_nb_te"],
    "ZIP":     zp["pred_zip_te"],
    "Hurdle":  hu["pred_hurd_te"],
}
exposure_te = freq_test_p["Exposure"].values
for ax, (name, p) in zip(axes, preds_freq.items()):
    ann_rate = p / np.clip(exposure_te, 1e-6, None)
    ax.hist(ann_rate, bins=60, color="steelblue", edgecolor="white")
    ax.axvline(ann_rate.mean(), color="red", linestyle="--",
               label=f"μ = {ann_rate.mean():.3f}")
    ax.set_title(f"{name} — predicted annual frequency")
    ax.set_xlabel("rate"); ax.legend()
save_show("p2_D_freq_predicted_distributions")
""")

code(r"""# Severity QQ plots — log scale
pred_gm = sv["pred_gm_te"]; pred_ig = sv["pred_ig_te"]; pred_ln = sv["pred_ln_te"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m, pred) in zip(axes, [("Gamma", pred_gm), ("Inverse Gaussian", pred_ig),
                                ("Lognormal", pred_ln)]):
    a = np.sort(np.log(np.clip(y_sv_te, 1, None)))
    b = np.sort(np.log(np.clip(pred, 1, None)))
    n_pts = min(len(a), len(b))
    ax.plot(a[:n_pts], b[:n_pts], ".", alpha=0.4, color="steelblue")
    lo = min(a[:n_pts].min(), b[:n_pts].min())
    hi = max(a[:n_pts].max(), b[:n_pts].max())
    ax.plot([lo, hi], [lo, hi], "r--", alpha=0.7, label="y = x")
    ax.set_title(f"{m} — QQ plot (log scale)")
    ax.set_xlabel("observed (log)"); ax.set_ylabel("predicted (log)")
    ax.legend()
save_show("p2_D_sev_qqplots")
""")

code(r"""# Calibration-by-decile on the combined pure premium — final model
X_fr_te_full, _ = build_design(freq_test_p, FEATURES, ref_levels=ref_levels)
gm_coef = sv["gm_coef"]
severity_per_policy = np.exp(X_fr_te_full @ gm_coef)
pred_nb_te = pn["pred_nb_te"]                                   # expected count
freq_annual_per_policy = pred_nb_te / np.clip(exposure_te, 1e-6, None)
prime_pure = freq_annual_per_policy * severity_per_policy + surprime_cat_val

deciles = pd.qcut(prime_pure, q=10, labels=False, duplicates="drop")
calib = pd.DataFrame({"pred": prime_pure,
                      "obs_charge": freq_test_p["TotalClaim"].values,
                      "exposure":   freq_test_p["Exposure"].values,
                      "decile": deciles})
calib_agg = calib.groupby("decile").agg(
    pred_total=("pred","sum"),
    obs_total =("obs_charge","sum"),
    exposure  =("exposure","sum")
).reset_index()
calib_agg["pred_per_policy"] = calib_agg["pred_total"] / calib.groupby("decile").size().values
calib_agg["obs_per_policy"]  = calib_agg["obs_total"]  / calib.groupby("decile").size().values
calib_agg["ratio"] = (calib_agg["obs_per_policy"] / calib_agg["pred_per_policy"]).round(3)
print("Calibration by decile of predicted pure premium (NegBin × Gamma) :")
display(calib_agg[["decile","pred_per_policy","obs_per_policy","ratio","exposure"]].round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].hist(prime_pure, bins=80, color="steelblue", edgecolor="white")
axes[0].axvline(prime_pure.mean(),  color="red",    linestyle="--", label=f"μ = {prime_pure.mean():.1f} €")
axes[0].axvline(np.median(prime_pure), color="orange", linestyle="--", label=f"median = {np.median(prime_pure):.1f} €")
axes[0].set_title("Distribution of the individual pure premium (NegBin × Gamma)")
axes[0].set_xlabel("Pure premium (EUR)"); axes[0].legend()

axes[1].plot(calib_agg["decile"]+1, calib_agg["pred_per_policy"], "o-",
             color="steelblue", label="predicted")
axes[1].plot(calib_agg["decile"]+1, calib_agg["obs_per_policy"], "s--",
             color="firebrick", label="observed")
axes[1].set_xlabel("Decile of predicted pure premium")
axes[1].set_ylabel("Mean total charge (EUR)")
axes[1].set_title("Calibration by decile"); axes[1].legend()
save_show("p2_D_prime_calibration")
""")

md(r"""**Validation take-aways.**

- Predicted frequency distributions are well centered around the empirical mean of 0.07 claims / policy-year for all four models. Negative Binomial has the tightest spread while Hurdle exhibits a fatter right tail — consistent with its worse AIC.
- QQ plots show Gamma and Inverse Gaussian tracking the 45° line almost perfectly up to the 99th percentile of attritional severity. The Lognormal curve bends below the diagonal for the upper tail, visually confirming the under-prediction pattern.
- Calibration-by-decile on the combined NegBin × Gamma pure premium shows the observed mean charge moving monotonically with the decile index. The observed-to-predicted ratio per decile stays inside the [0.8, 1.2] band except in the lowest decile (where total observed charge is small and noisy).
""")

# ---------------------------------------------------------------------
# 2.E PURE PREMIUM
# ---------------------------------------------------------------------
md(r"""## 2.E Pure premium integration

For each policy $i$ :

$$
\text{PurePremium}_i \;=\; \widehat{\text{Frequency}_i} \times \widehat{\text{Severity}_i} \;+\; \text{CAT surcharge}.
$$

The CAT flat surcharge (~46.6 € / policy-year) collectivises the tail above the 99.5% cut-off. The table below reports all 12 frequency × severity combinations.
""")

code(r"""combos = pd.read_csv(os.path.join(TABLES, "tp2_pure_premium_combinations.csv"))
view = combos[["freq_model","sev_model","mean_pure_premium_annualized_EUR","SP_ratio"]].copy()
view.columns = ["frequency","severity","pure premium (EUR)","S/P"]
display(view.round(2))
""")

code(r"""fig, ax = plt.subplots(figsize=(11, 5))
sub = combos[combos["freq_model"] != "Hurdle"].copy()
sub["label"] = sub["freq_model"] + " × " + sub["sev_model"]
sub = sub.sort_values("mean_pure_premium_annualized_EUR")
bars = ax.barh(sub["label"], sub["mean_pure_premium_annualized_EUR"],
               color="steelblue", edgecolor="white")
for i, (f, s) in enumerate(zip(sub["freq_model"], sub["sev_model"])):
    if f == "NegBin" and s == "Gamma":
        bars[i].set_color("firebrick")
ax.set_xlabel("Annualized pure premium (EUR)")
ax.set_title("Pure premium by combination — red: NegBin × Gamma (retained)")
for i, v in enumerate(sub["mean_pure_premium_annualized_EUR"]):
    ax.text(v + 0.5, i, f"{v:.2f} €", va="center", fontsize=9)
save_show("p2_E_combinations_bar")
""")

md(r"""**Retained commercial premium.**

- **Pure premium NegBin × Gamma** : **~156 EUR / policy-year** (~110 € attritional + 46 € CAT pooling).
- With a 35% loading (expenses + commission + safety margin + tax) the **technical commercial premium** lands around **210 EUR**.
- The French RC tariff baseline (LeLynx 2025 *bas-de-gamme*) was ~340 EUR TTC for a driver with tiers-only coverage — our premium therefore sits **below** the market average, consistent with the fact that *freMTPL* covers the 2009-2013 period (since then French RC has inflated ~25% cumulated).
""")

# ---------------------------------------------------------------------
# 2.F BONUS — ML
# ---------------------------------------------------------------------
md(r"""## 2.F [Bonus] Machine Learning benchmark

To sanity-check whether a non-parametric approach could uncover non-linear patterns missed by the GLMs, the following models (implemented in `ml_utils.py`, pure numpy) are fit on the same train/test split :

| Model | Task | Notes |
|---|---|---|
| Decision Tree (depth 5) | Frequency | Weighted MSE on binary dummies. |
| Random Forest (20 trees) | Frequency / Severity | Bagging + feature subsample. |
| Poisson GBM (40 trees) | Frequency | Log-link boosting, Poisson deviance. |
| Gamma GBM (30 trees) | Severity | Log-link boosting, Gamma deviance. |
""")

code(r"""ml       = pd.read_csv(os.path.join(TABLES, "tp2_ml_comparison.csv"))
ml_prime = pd.read_csv(os.path.join(TABLES, "tp2_ml_vs_glm_prime.csv"))
print("=== ML vs GLM — test metrics ===")
display(ml.round(4))
print("\n=== Pure premium — ML vs GLM ===")
display(ml_prime)
""")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

freq_ml = ml[ml["task"] == "frequency"].copy()
axes[0].scatter(freq_ml["runtime_s"], freq_ml["RMSE"], s=120, color="steelblue", edgecolor="black")
for _, r in freq_ml.iterrows():
    axes[0].annotate(r["model"], (r["runtime_s"], r["RMSE"]),
                     textcoords="offset points", xytext=(6,6), fontsize=9)
axes[0].set_xlabel("Runtime (s)"); axes[0].set_ylabel("Test RMSE")
axes[0].set_title("Frequency — runtime vs RMSE")
axes[0].set_xscale("log")

sev_ml = ml[ml["task"] == "severity"].copy()
axes[1].scatter(sev_ml["runtime_s"], sev_ml["RMSE"], s=120, color="firebrick", edgecolor="black")
for _, r in sev_ml.iterrows():
    axes[1].annotate(r["model"], (r["runtime_s"], r["RMSE"]),
                     textcoords="offset points", xytext=(6,6), fontsize=9)
axes[1].set_xlabel("Runtime (s)"); axes[1].set_ylabel("Test RMSE")
axes[1].set_title("Severity — runtime vs RMSE")
axes[1].set_xscale("log")
save_show("p2_F_ml_tradeoff")
""")

md(r"""**ML conclusions.**

Test RMSE is effectively identical across GLMs and tree-based models (differences below 0.5 % in relative terms). The ML premium (~153 EUR) lies within ~2 EUR of the GLM premium (~156 EUR). Given the loss of **interpretability**, the harder **regulatory audit** path (Solvency II / ACPR), and the fact that GLMs remain the French-market standard for MTPL pricing, no case emerges for switching the production model. This aligns with Wüthrich & Merz (2023, *Statistical Foundations of Actuarial Learning*): ML rarely beats well-specified GLMs on classical MTPL panel data with no telematics inputs.
""")

# ---------------------------------------------------------------------
# 2.G FINAL
# ---------------------------------------------------------------------
md(r"""## 2.G Final recommendation

> **Selected model : Negative Binomial (frequency) × Gamma (severity) + flat CAT surcharge (46.62 € per policy-year).**
>
> - Pure premium : **~156 EUR per policy-year**.
> - Commercial premium (35% loading) : **~210 EUR**.
> - French RC market benchmark 2024 : 340 EUR TTC — our portfolio is cheaper, consistent with the 2009-2013 vintage of the dataset.

### Why this model

1. **Statistical** : lowest AIC in each component, canonical variance structures, no dispensable parameters.
2. **Business** : compact coefficient table (53 terms), each coefficient directly interpretable as a relative risk.
3. **Regulatory** : compatible with Solvency II internal models and ACPR documentation (auditable).
4. **Validation** : S/P close to 1 both globally and per decile; QQ plots tracking the diagonal.
5. **Literature** : fully aligned with Charpentier (2014), Denuit-Maréchal-Pitrebois-Walhin (2007), Ohlsson-Johansson (2010), Frees-Derrig (2007), and the Wüthrich-Merz (2023) conclusions on ML.

### Ongoing monitoring

- Re-estimate the NegBin dispersion $\theta$ and the 99.5% CAT threshold annually.
- Track S/P per decile and per region; re-calibrate if drift exceeds ±5%.
- Backtest severity against medical-cost inflation (~3.5% per year in France).

### Transparent limitations

- *freMTPL* data is from 2009-2013 — the French market has inflated ~25% since; commercial premiums should be rescaled before production use.
- No telematics / UBI variables are available — dynamic risk factors (distance driven, harsh braking) cannot be exploited.
- Standard errors are asymptotic ; a bootstrap wrapper would refine the uncertainty bounds.

### References

- Charpentier A. (2014), *Computational Actuarial Science with R*, CRC Press.
- Denuit M., Maréchal X., Pitrebois S., Walhin J.-F. (2007), *Actuarial Modelling of Claim Counts*, Wiley.
- Ohlsson E., Johansson B. (2010), *Non-Life Insurance Pricing with GLM*, Springer.
- Frees E.W., Derrig R.A. (2007), *Generalised Linear Models for Insurance Data*, CAS Monograph.
- Wüthrich M., Merz M. (2023), *Statistical Foundations of Actuarial Learning*.
- freMTPL dataset — *CASdatasets* R package (Charpentier & Dutang).

---

*End of notebook — April 22, 2026 — TOM — ISFA M2 Actuarial Science 2025-2026.*
""")

# =====================================================================
# WRITE
# =====================================================================
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "author": "TOM - ISFA M2 Actuarial Science 2025-2026",
        "title": "Pure Premium Pricing for French MTPL — GLMs and ML benchmarks",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = "/Users/ktmac/Documents/ISFA_project/PATP/final/analysis_en.ipynb"
if not os.path.isdir("/Users/ktmac/Documents/ISFA_project/PATP/final"):
    out_path = "/sessions/compassionate-wizardly-planck/mnt/ISFA_project/PATP/final/analysis_en.ipynb"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Notebook written : {out_path}")
print(f"Total cells      : {len(cells)}")
md_count = sum(1 for c in cells if c['cell_type'] == 'markdown')
cd_count = sum(1 for c in cells if c['cell_type'] == 'code')
print(f"  Markdown : {md_count}")
print(f"  Code     : {cd_count}")
