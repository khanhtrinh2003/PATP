"""
Stage 1 - TP1: Préparation des données + EDA
============================================
Sauvegarde des DataFrames préparés au format parquet.
"""
import os, sys, warnings, pickle
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
TABLES = os.path.join(ROOT, "tables")
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)
np.random.seed(123)
sns.set_theme(style="whitegrid", context="notebook", palette="muted")

def save_tab(df, name): df.to_csv(os.path.join(TABLES, name + ".csv"), index=False)
def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, name + ".png"), dpi=110, bbox_inches="tight")
    plt.close()

# Load
fre = pd.read_csv(os.path.join(PROJECT, "fre.csv"))
sev = pd.read_csv(os.path.join(PROJECT, "sev.csv"))
print(f"fre={fre.shape}, sev={sev.shape}")

# Q2 merge
sev_all = sev.merge(fre, on="PolicyID", how="left")
charge = sev.groupby("PolicyID", as_index=False)["ClaimAmount"].sum().rename(
    columns={"ClaimAmount": "TotalClaim"})
freq_all = fre.merge(charge, on="PolicyID", how="left")
freq_all["TotalClaim"] = freq_all["TotalClaim"].fillna(0.0)

# Q3 clean
freq_all = freq_all[(freq_all["Exposure"] <= 1) & (freq_all["CarAge"] <= 98)].copy()
sev_all = sev_all[(sev_all["Exposure"] <= 1) & (sev_all["CarAge"] <= 98)].copy()
print(f"after clean: freq_all={freq_all.shape}, sev_all={sev_all.shape}")

# Q4 CAT
thres = float(sev_all["ClaimAmount"].quantile(0.995))
sev_attri = sev_all[sev_all["ClaimAmount"] <= thres].copy()
sev_atyp = sev_all[sev_all["ClaimAmount"] > thres].copy()
total_cat = sev_atyp["ClaimAmount"].sum()
total_attr = sev_attri["ClaimAmount"].sum()
total_all = sev_all["ClaimAmount"].sum()
tot_exposure = freq_all["Exposure"].sum()
surprime_cat = total_cat / tot_exposure
cat_sum = pd.DataFrame({
    "threshold_q995": [thres],
    "n_attritional_claims": [len(sev_attri)],
    "n_atypical_claims": [len(sev_atyp)],
    "share_atypical_count": [len(sev_atyp) / len(sev_all)],
    "share_atypical_amount": [total_cat / total_all],
    "surprime_cat_per_year_exposure": [surprime_cat],
})
save_tab(cat_sum, "q4_cat_summary")
print(cat_sum.to_string(index=False))

# Densities plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(sev_all["ClaimAmount"], bins=100, log=True); axes[0].set_title("Sévérité globale (log-y)")
axes[0].set_xlabel("Montant (€)")
axes[1].hist(sev_attri["ClaimAmount"], bins=80); axes[1].set_title(f"Attritionnelle (≤{thres:.0f}€)")
axes[1].set_xlabel("Montant (€)")
axes[2].hist(sev_atyp["ClaimAmount"], bins=40, color="firebrick")
axes[2].set_title(f"Atypique (>{thres:.0f}€)"); axes[2].set_xlabel("Montant (€)")
save_fig("q4_severity_densities")

fig, ax = plt.subplots(figsize=(9, 4))
sns.kdeplot(np.log(sev_attri["ClaimAmount"]), ax=ax, label="attritionnelle", fill=True)
sns.kdeplot(np.log(sev_atyp["ClaimAmount"]), ax=ax, label="atypique", color="red", fill=True)
ax.set_xlabel("log(ClaimAmount)"); ax.set_title("Densités (log)"); ax.legend()
save_fig("q4_kde_log_severity")

# Q5 stats
sin_status = freq_all["ClaimNb"].apply(lambda x: "sinistré" if x > 0 else "non-sinistré")
cs = sin_status.value_counts().to_frame("n"); cs["share"] = cs["n"] / len(freq_all)
save_tab(cs.reset_index().rename(columns={"index": "status"}), "q5_claim_status_frequency")
annual = freq_all.groupby(sin_status)["TotalClaim"].agg(["mean", "std", "median", "sum"]).reset_index()
annual = annual.rename(columns={"ClaimNb": "status"})
save_tab(annual, "q5_annual_charge_by_status")

sev_summary = pd.DataFrame({
    "metric": ["mean","median","std","min","max","q75","q95","q99"],
    "severity_global": [sev_all["ClaimAmount"].mean(), sev_all["ClaimAmount"].median(),
        sev_all["ClaimAmount"].std(), sev_all["ClaimAmount"].min(), sev_all["ClaimAmount"].max(),
        sev_all["ClaimAmount"].quantile(0.75), sev_all["ClaimAmount"].quantile(0.95),
        sev_all["ClaimAmount"].quantile(0.99)],
    "severity_attritional": [sev_attri["ClaimAmount"].mean(), sev_attri["ClaimAmount"].median(),
        sev_attri["ClaimAmount"].std(), sev_attri["ClaimAmount"].min(), sev_attri["ClaimAmount"].max(),
        sev_attri["ClaimAmount"].quantile(0.75), sev_attri["ClaimAmount"].quantile(0.95),
        sev_attri["ClaimAmount"].quantile(0.99)],
    "severity_atypical": [sev_atyp["ClaimAmount"].mean(), sev_atyp["ClaimAmount"].median(),
        sev_atyp["ClaimAmount"].std(), sev_atyp["ClaimAmount"].min(), sev_atyp["ClaimAmount"].max(),
        sev_atyp["ClaimAmount"].quantile(0.75), sev_atyp["ClaimAmount"].quantile(0.95),
        sev_atyp["ClaimAmount"].quantile(0.99)],
})
save_tab(sev_summary, "q5_severity_summaries")

for v in ["Power","Gas","Region","Brand"]:
    t = freq_all[v].value_counts().to_frame("n"); t["share"] = t["n"] / len(freq_all)
    save_tab(t.reset_index().rename(columns={"index": v}), f"q5_distribution_{v}")

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, v in zip(axes.flatten(), ["Exposure","DriverAge","CarAge","Density","ClaimNb","TotalClaim"]):
    s = freq_all[v]
    if v == "Density":
        ax.hist(np.log10(np.clip(s, 1, None)), bins=40); ax.set_xlabel("log10(Density)")
    elif v == "TotalClaim":
        pos = s[s > 0]
        ax.hist(np.log10(np.clip(pos, 1, None)), bins=40, color="firebrick")
        ax.set_xlabel("log10(TotalClaim>0)")
    else:
        ax.hist(s, bins=40); ax.set_xlabel(v)
    ax.set_title(v)
save_fig("q5_univariate_distributions")

biv_qual = []
for v in ["Power","Gas","Region","Brand"]:
    g = sev_attri.groupby(v)["ClaimAmount"].agg(["count","mean","std"]).reset_index()
    g.columns = [v,"n","mean_attri","std_attri"]
    g["variable"] = v; g = g.rename(columns={v: "modality"})
    biv_qual.append(g[["variable","modality","n","mean_attri","std_attri"]])
save_tab(pd.concat(biv_qual, ignore_index=True), "q5_attritional_bivariate_qualitative")

rows = []
for v in ["DriverAge","CarAge","Density","Exposure"]:
    s = sev_attri[[v,"ClaimAmount"]].dropna()
    rows.append({"variable": v,
                 "pearson": float(s.corr("pearson").iloc[0,1]),
                 "spearman": float(s.corr("spearman").iloc[0,1])})
save_tab(pd.DataFrame(rows), "q5_attritional_bivariate_quantitative")

# Q6 regroupement
def make_groups(df):
    df = df.copy()
    power_map = {"d":"d","e":"e-f","f":"e-f","g":"g-h","h":"g-h",
        "i":"i-j-k","j":"i-j-k","k":"i-j-k","l":"l-o","m":"m-n","n":"m-n","o":"l-o"}
    df["PowerGroup"] = df["Power"].map(power_map)
    brand_map = {"Renault, Nissan or Citroen":"French","Opel, General Motors or Ford":"US",
        "Mercedes, Chrysler or BMW":"US","Japanese (except Nissan) or Korean":"Asian",
        "Fiat":"Italy_Germany","Volkswagen, Audi, Skoda or Seat":"Italy_Germany",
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

freq_all = make_groups(freq_all)
sev_all = make_groups(sev_all)
sev_attri = make_groups(sev_attri)
sev_atyp = make_groups(sev_atyp)

for v in ["PowerGroup","BrandGroup","RegionGroup","DriverAgeClass","CarAgeClass","DensityClass"]:
    t = freq_all.groupby(v)["Exposure"].sum().to_frame("exposure").reset_index()
    t["n_policies"] = freq_all.groupby(v).size().values
    save_tab(t, f"q6_distribution_{v}")

# Q7 corrélations
quanti = freq_all[["ClaimNb","TotalClaim","DriverAge","CarAge","Exposure","Density"]]
corr_p = quanti.corr("pearson")
corr_p.to_csv(os.path.join(TABLES, "q7_numeric_correlation_pearson.csv"))
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(corr_p, annot=True, cmap="RdBu_r", center=0, fmt=".2f", ax=ax)
ax.set_title("Corrélation Pearson - variables quantitatives")
save_fig("q7_numeric_correlation")

def cramers_v(x, y):
    conf = pd.crosstab(x, y).values
    n = conf.sum()
    exp = np.outer(conf.sum(1), conf.sum(0)) / n
    chi2 = np.sum((conf - exp) ** 2 / np.where(exp > 0, exp, 1))
    r, c = conf.shape
    phi2 = chi2 / n
    phi2cor = max(phi2 - (r-1)*(c-1)/(n-1), 0)
    rcor = r - (r-1)**2/(n-1); ccor = c - (c-1)**2/(n-1)
    return np.sqrt(phi2cor / max(min(rcor-1, ccor-1), 1e-12))

qual_cols = ["PowerGroup","BrandGroup","RegionGroup","Gas",
             "DriverAgeClass","CarAgeClass","DensityClass"]
V = np.zeros((len(qual_cols),)*2)
for i,a in enumerate(qual_cols):
    for j,b in enumerate(qual_cols):
        V[i,j] = 1.0 if i==j else cramers_v(freq_all[a], freq_all[b])
V_df = pd.DataFrame(V, index=qual_cols, columns=qual_cols)
V_df.to_csv(os.path.join(TABLES, "q7_cramers_v_qualitative.csv"))
fig, ax = plt.subplots(figsize=(8,7))
sns.heatmap(V_df, annot=True, cmap="viridis", fmt=".2f", ax=ax)
ax.set_title("Cramér's V - variables qualitatives")
save_fig("q7_cramers_v")

# Q8 profil de référence (modalité la plus exposée)
ref_levels = {}
size_rows = []
for v in qual_cols:
    top = freq_all.groupby(v)["Exposure"].sum().sort_values(ascending=False).index[0]
    ref_levels[v] = top
    size_rows.append({"variable": v, "ref_modality": top,
                     "ref_exposure": float(freq_all[freq_all[v]==top]["Exposure"].sum())})
mask = np.ones(len(freq_all), dtype=bool)
for v, lv in ref_levels.items(): mask &= (freq_all[v] == lv)
ref_pop = freq_all[mask]
rs = pd.DataFrame({"criterion": list(ref_levels.keys()),
                   "reference_level": list(ref_levels.values())})
rs.loc[len(rs)] = ["ref_population_N", str(len(ref_pop))]
rs.loc[len(rs)] = ["ref_population_Exposure", f"{ref_pop['Exposure'].sum():.1f}"]
save_tab(rs, "q8_reference_profile")
save_tab(pd.DataFrame(size_rows), "q8_reference_profile_exposure_by_var")

# Q9 split 80/20
n = len(freq_all)
idx = np.arange(n); np.random.seed(123); np.random.shuffle(idx)
n_tr = int(4*n/5); id_tr, id_te = idx[:n_tr], idx[n_tr:]
freq_train = freq_all.iloc[id_tr].reset_index(drop=True)
freq_test = freq_all.iloc[id_te].reset_index(drop=True)
ids_tr = set(freq_train["PolicyID"])
sev_train = sev_all[sev_all["PolicyID"].isin(ids_tr)].copy()
sev_test = sev_all[~sev_all["PolicyID"].isin(ids_tr)].copy()
attri_train = sev_attri[sev_attri["PolicyID"].isin(ids_tr)].copy()
attri_test = sev_attri[~sev_attri["PolicyID"].isin(ids_tr)].copy()
atyp_train = sev_atyp[sev_atyp["PolicyID"].isin(ids_tr)].copy()
atyp_test = sev_atyp[~sev_atyp["PolicyID"].isin(ids_tr)].copy()

split = pd.DataFrame({
    "sample":["freq_train","freq_test","sev_train","sev_test",
              "attri_train","attri_test","atyp_train","atyp_test"],
    "n_rows":[len(freq_train),len(freq_test),len(sev_train),len(sev_test),
              len(attri_train),len(attri_test),len(atyp_train),len(atyp_test)],
    "total_exposure":[freq_train["Exposure"].sum(),freq_test["Exposure"].sum(),
                      sev_train["Exposure"].sum(),sev_test["Exposure"].sum(),
                      attri_train["Exposure"].sum(),attri_test["Exposure"].sum(),
                      atyp_train["Exposure"].sum(),atyp_test["Exposure"].sum()],
})
save_tab(split, "q9_split_summary")
print(split.to_string(index=False))

# cleaning summary
save_tab(pd.DataFrame({
    "step":["initial","after Exposure<=1 & CarAge<=98"],
    "n_freq":[413169, len(freq_all)]}), "q3_cleaning_summary")

# Persist datasets for stage 2
state = {
    "freq_train": freq_train, "freq_test": freq_test,
    "attri_train": attri_train, "attri_test": attri_test,
    "atyp_train": atyp_train, "atyp_test": atyp_test,
    "ref_levels": ref_levels,
    "threshold": thres,
    "surprime_cat": surprime_cat,
    "features": ["PowerGroup","CarAgeClass","DriverAgeClass","BrandGroup","Gas","RegionGroup","DensityClass"],
}
with open(os.path.join(ROOT, "state_tp1.pkl"), "wb") as f:
    pickle.dump(state, f)
print(f"State saved. surprime_cat={surprime_cat:.4f}, threshold={thres:.2f}")
print("=== STAGE 1 DONE ===")
