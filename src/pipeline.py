"""Predictive-modelling pipeline for the Data Science Capstone.

Research question (extends the Task 1 preregistration):
    Is annual rainfall associated with crop yield (t/ha) across Indian crops, states and
    seasons (1997-2020) after adjusting for crop, state, season and crop year, and does
    rainfall improve the prediction of yield in future years?
    H0: no adjusted association.  H1: a non-zero adjusted association.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TEST_FROM_YEAR = 2015          # train: <= 2014, hold-out test: >= 2015
NUM_ALL = ["rain_z", "log_fert", "log_pest", "log_area", "Crop_Year"]
EXPOSURE = ["rain_z"]            # standardised annual rainfall (z-score; preregistered exposure)
INPUTS = ["log_fert", "log_pest"]  # additional agronomic controls
CAT = ["Crop", "Season", "State"]
RAW_NUM = ["Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"]
REQUIRED = RAW_NUM + CAT + ["Crop_Year"]


# --------------------------------------------------------------------- data
def load_raw():
    """Real Kaggle file if present, otherwise the synthetic stand-in (clearly flagged)."""
    real = ROOT / "data" / "raw" / "crop_yield.csv"
    if real.exists():
        return pd.read_csv(real), "real"
    syn = ROOT / "data" / "synthetic" / "crop_yield_synthetic.csv"
    if not syn.exists():
        from src.make_synthetic import make_synthetic
        make_synthetic().to_csv(syn, index=False)
    return pd.read_csv(syn), "synthetic"


def clean(raw):
    missing_cols = [c for c in REQUIRED if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Required columns missing: {missing_cols}")
    log = {"rows_raw": int(len(raw))}
    df = raw.copy()
    for c in CAT:
        df[c] = df[c].astype(str).str.strip()
    df = df.drop_duplicates()
    log["after_dedup"] = int(len(df))
    log["missing_cells"] = int(df[RAW_NUM + CAT + ["Crop_Year"]].isna().sum().sum())
    df = df.dropna(subset=RAW_NUM + CAT + ["Crop_Year"])
    df = df[(df.Area > 0) & (df.Yield > 0) & (df.Fertilizer > 0) & (df.Pesticide >= 0)
            & (df.Annual_Rainfall > 0)].copy()
    log["after_validity"] = int(len(df))
    df["fert_per_ha"] = df.Fertilizer / df.Area
    df["pest_per_ha"] = df.Pesticide / df.Area
    df["log_yield"] = np.log(df.Yield)
    # robust within-crop outlier rule (|robust z| > 5 on log yield)
    g = df.groupby("Crop")["log_yield"]
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median()).replace(0, np.nan)
    z = 0.6745 * (df.log_yield - med) / mad
    keep = ~(z.abs() > 5)
    log["outliers_removed"] = int((~keep).sum())
    df = df[keep].copy()
    # winsorise input intensities at the 0.5/99.5 percentiles
    for c in ["fert_per_ha", "pest_per_ha"]:
        lo, hi = df[c].quantile([0.005, 0.995])
        df[c] = df[c].clip(lo, hi)
    df["log_fert"] = np.log(df.fert_per_ha)
    df["log_pest"] = np.log1p(df.pest_per_ha)
    df["log_area"] = np.log(df.Area)
    df["rain_z"] = (df.Annual_Rainfall - df.Annual_Rainfall.mean()) / df.Annual_Rainfall.std()
    log["rows_final"] = int(len(df))
    return df.reset_index(drop=True), log


# ------------------------------------------------------------------ models
def build(model_name, num):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    est = {"Crop-mean baseline": None,
           "Ridge regression": Ridge(alpha=1.0),
           "Random forest": RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.4,
                                                  n_jobs=-1, random_state=SEED),
           "Gradient boosting": HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08,
                                                              max_leaf_nodes=24, random_state=SEED)}[model_name]
    if est is None:   # crop-only mean as a deliberately strong naive baseline
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Crop"])])
        est = Ridge(alpha=1e-6)
    return Pipeline([("pre", pre), ("est", est)])


def metrics(y_log, p_log):
    ape = np.abs(np.exp(p_log) - np.exp(y_log)) / np.exp(y_log)
    return {"r2": float(r2_score(y_log, p_log)),
            "rmse_log": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "mdape": float(np.median(ape))}


MIN_CLUSTERS = 30   # State-Year clustering is "supported" when there are at least this many clusters


def cluster_groups(d):
    """Preregistered clusters: State-Year. Falls back to State if too few State-Year clusters exist."""
    sy = d.State.astype(str) + "_" + d.Crop_Year.astype(int).astype(str)
    if sy.nunique() >= MIN_CLUSTERS:
        return pd.factorize(sy)[0], "State-Year"
    return pd.factorize(d.State)[0], "State"


def ols_fit(formula, d, cov="state_year"):
    """cov: 'state_year' (preregistered primary), 'state', or 'hc3' (additional sensitivity only)."""
    if cov == "hc3":
        return smf.ols(formula, d).fit(cov_type="HC3")
    if cov == "state":
        return smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.State)[0]})
    groups, _ = cluster_groups(d)
    return smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": groups})


def summarise(m, name, outcome, unit):
    ci = m.conf_int().loc["rain_z"]
    b = float(m.params["rain_z"])
    out = {"name": name, "outcome": outcome, "unit": unit, "coef": b, "ci_low": float(ci[0]),
           "ci_high": float(ci[1]), "p": float(m.pvalues["rain_z"]), "n": int(m.nobs)}
    if unit == "log":
        out["pct_effect"] = float(100 * (np.exp(b) - 1))
    return out


def run(df, data_source, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = {"data_source": data_source}
    feats = NUM_ALL + CAT
    train = df[df.Crop_Year < TEST_FROM_YEAR].reset_index(drop=True)
    test = df[df.Crop_Year >= TEST_FROM_YEAR].reset_index(drop=True)
    res["split"] = {"train_rows": len(train), "test_rows": len(test), "test_from_year": TEST_FROM_YEAR,
                    "year_min": int(df.Crop_Year.min()), "year_max": int(df.Crop_Year.max())}

    # ---- descriptive ----
    res["eda"] = {"n_states": int(df.State.nunique()), "n_crops": int(df.Crop.nunique()),
                  "n_seasons": int(df.Season.nunique())}
    desc = df[["Yield", "Annual_Rainfall", "fert_per_ha", "pest_per_ha", "Area"]].describe().T
    res["describe"] = {k: {s: float(desc.loc[k, s]) for s in ["mean", "50%", "std", "min", "max"]}
                       for k in desc.index}
    rho, p = stats.spearmanr(df.Annual_Rainfall, df.Yield)
    res["spearman_overall"] = {"rho": float(rho), "p": float(p)}
    within = []
    for c, g in df.groupby("Crop"):
        if len(g) >= 100:
            within.append(stats.spearmanr(g.Annual_Rainfall, g.Yield)[0])
    within = np.array([w for w in within if np.isfinite(w)])
    res["spearman_within_crop"] = {"n_crops": int(len(within)), "median": float(np.median(within)),
                                   "share_positive": float((within > 0).mean())}

    # ---- preregistered inference: multiple linear regression, outcome = crop yield (t/ha) ----
    # main predictor: standardised annual rainfall; adjustment: crop, state, season, crop year;
    # SE clustered by State-Year (State if too few State-Year clusters); two-sided test at alpha = 0.05
    f_pre = "Yield ~ rain_z + Crop_Year + C(Crop) + C(State) + C(Season)"
    f_red = "Yield ~ Crop_Year + C(Crop) + C(State) + C(Season)"
    groups, cl_name = cluster_groups(df)
    res["cluster"] = {"type": cl_name, "n_clusters": int(len(np.unique(groups)))}
    m1 = ols_fit(f_pre, df)
    plain = smf.ols(f_pre, df).fit()
    r2_red = smf.ols(f_red, df).fit().rsquared
    s1 = summarise(m1, "Preregistered model", "Yield (t/ha)", "t/ha")
    s1.update({"r2": float(plain.rsquared), "partial_r2": float(plain.rsquared - r2_red),
               "std_beta": float(m1.params["rain_z"] / df.Yield.std()),
               "pct_of_mean": float(100 * m1.params["rain_z"] / df.Yield.mean()),
               "rain_mean_mm": float(df.Annual_Rainfall.mean()), "rain_sd_mm": float(df.Annual_Rainfall.std()),
               "year_coef": float(m1.params["Crop_Year"])})
    res["ols"] = s1
    d2 = df.copy()
    mq = ols_fit("Yield ~ rain_z + I(rain_z**2) + Crop_Year + C(Crop) + C(State) + C(Season)", d2)
    res["quad"] = {"coef": float(mq.params["I(rain_z ** 2)"]), "p": float(mq.pvalues["I(rain_z ** 2)"])}

    # ---- robustness and sensitivity analyses ----
    lo, hi = df.Yield.quantile([.01, .99])
    rob = [summarise(m1, f"1. Preregistered: {cl_name}-clustered SE", "Yield (t/ha)", "t/ha"),
           summarise(ols_fit(f_pre, df, "hc3"), "2. Sensitivity: HC3 robust SE (additional, not primary)", "Yield (t/ha)", "t/ha"),
           summarise(ols_fit(f_pre, df, "state"), "3. Sensitivity: State-clustered SE", "Yield (t/ha)", "t/ha"),
           summarise(ols_fit(f_pre.replace("Yield", "log_yield", 1), df), "4. Sensitivity: log-yield outcome", "log yield", "log"),
           summarise(ols_fit(f_pre + " + log_fert + log_pest + log_area", df), "5. Add fertilizer, pesticide, area controls", "Yield (t/ha)", "t/ha"),
           summarise(ols_fit(f_pre, df[(df.Yield >= lo) & (df.Yield <= hi)]), "6. Trim top and bottom 1% of yield", "Yield (t/ha)", "t/ha"),
           summarise(ols_fit(f_pre, df[df.Crop_Year < df.Crop_Year.max()]), "7. Exclude the final (partial) year", "Yield (t/ha)", "t/ha")]
    # post-hoc diagnostic: crops recorded on a very different scale (e.g. nuts per hectare) can dominate raw yield
    med_y = df.groupby("Crop").Yield.median().sort_values(ascending=False)
    big = med_y[med_y > 100].index.tolist()
    res["unit_scale_crops"] = {"threshold": 100, "crops": big, "top5": {k: float(v) for k, v in med_y.head(5).items()}}
    if big:
        rob.append(summarise(ols_fit(f_pre, df[~df.Crop.isin(big)]),
                             "8. Post-hoc, exploratory: exclude crops with median yield above 100", "Yield (t/ha)", "t/ha"))
    res["robustness"] = rob

    # ---- model selection: state-grouped CV on the TRAIN period only ----
    names = ["Crop-mean baseline", "Ridge regression", "Random forest", "Gradient boosting"]
    gkf = GroupKFold(n_splits=5)
    cv = {}
    for n in names:
        sc = []
        for tr, va in gkf.split(train, groups=train.State):
            mdl = build(n, NUM_ALL).fit(train.loc[tr, feats], train.loc[tr, "log_yield"])
            sc.append(metrics(train.loc[va, "log_yield"].values, mdl.predict(train.loc[va, feats])))
        cv[n] = {k: float(np.mean([s[k] for s in sc])) for k in sc[0]}
        cv[n]["r2_sd"] = float(np.std([s["r2"] for s in sc]))
    res["cv"] = cv
    best = min([n for n in names if n != "Crop-mean baseline"], key=lambda n: cv[n]["rmse_log"])
    res["best_model"] = best

    # ---- hold-out evaluation (future years) ----
    fitted, hold, preds = {}, {}, {}
    for n in names:
        fitted[n] = build(n, NUM_ALL).fit(train[feats], train.log_yield)
        preds[n] = fitted[n].predict(test[feats])
        hold[n] = metrics(test.log_yield.values, preds[n])
    res["holdout"] = hold

    # ---- ablations: remove rainfall (H3) and, exploratory, fertilizer + pesticide ----
    y = test.log_yield.values

    def ablate(drop):
        num = [c for c in NUM_ALL if c not in drop]
        mdl = build(best, num).fit(train[num + CAT], train.log_yield)
        p_ab = mdl.predict(test[num + CAT])
        rng = np.random.default_rng(SEED)
        deltas = []
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            deltas.append(r2_score(y[i], preds[best][i]) - r2_score(y[i], p_ab[i]))
        return {"with": hold[best], "without": metrics(y, p_ab), "delta_r2": float(np.mean(deltas)),
                "delta_r2_ci": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]}
    res["ablation_rain"] = ablate(EXPOSURE)
    res["ablation_inputs"] = ablate(INPUTS)

    # ---- explainability ----
    pi = permutation_importance(fitted[best], test[feats], test.log_yield, n_repeats=5,
                                random_state=SEED, scoring="r2")
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
    res["perm_importance"] = {k: float(v) for k, v in imp.items()}
    grid = np.quantile(test.rain_z, np.linspace(0.05, 0.95, 19))
    pdp = []
    for g in grid:
        t = test[feats].copy()
        t["rain_z"] = g
        pdp.append(float(fitted[best].predict(t).mean()))
    res["pdp"] = {"rain_mm": [float(g * df.Annual_Rainfall.std() + df.Annual_Rainfall.mean()) for g in grid],
                  "pct_change": [float(100 * (np.exp(v - pdp[0]) - 1)) for v in pdp]}

    # ---- figures ----
    C1, C2, C3 = "#1f6f50", "#c9822b", "#33516b"
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    ax[0].hist(df.Yield.clip(upper=df.Yield.quantile(.99)), bins=50, color=C1)
    ax[0].set(title="Yield (t/ha), clipped at 99th pct", xlabel="t/ha", ylabel="records")
    ax[1].hist(df.log_yield, bins=50, color=C2)
    ax[1].set(title="log(yield)", xlabel="log t/ha")
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_yield_distribution.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    s = df.sample(min(6000, len(df)), random_state=SEED)
    ax[0].scatter(s.Annual_Rainfall, s.log_yield, s=3, alpha=.25, color=C1)
    ax[0].set(xlabel="annual rainfall (mm)", ylabel="log yield (t/ha)", title="Raw relationship (all crops pooled)")
    r = df.log_yield - df.groupby(["Crop", "State"]).log_yield.transform("mean")
    bins = pd.qcut(df.Annual_Rainfall, 15, duplicates="drop")
    bm = pd.DataFrame({"x": df.Annual_Rainfall, "r": r}).groupby(bins, observed=True).mean()
    ax[1].plot(bm.x, bm.r, "o-", color=C2)
    ax[1].set(xlabel="annual rainfall (mm), binned", ylabel="log yield minus crop-state mean",
              title="After removing crop and state differences")
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_rainfall_vs_yield.png", dpi=200); plt.close(fig)

    corr = df[["log_yield", "rain_z", "log_fert", "log_pest", "log_area", "Crop_Year"]].corr()
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = ["log yield", "rainfall", "log fert", "log pest", "log area", "year"]
    ax.set_xticks(range(6)); ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_yticks(range(6)); ax.set_yticklabels(lab)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, shrink=.8); fig.tight_layout()
    fig.savefig(fig_dir / "fig4_correlation.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3))
    x = np.arange(len(names)); w = .38
    ax.bar(x - w / 2, [cv[n]["r2"] for n in names], w, label="State-grouped CV (train period)", color=C3)
    ax.bar(x + w / 2, [hold[n]["r2"] for n in names], w, label="Hold-out 2015+", color=C1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("R² on log yield")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2); fig.tight_layout()
    fig.savefig(fig_dir / "fig5_model_comparison.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 3.1))
    ax[0].scatter(test.log_yield, preds[best], s=3, alpha=.3, color=C1)
    lo_, hi_ = test.log_yield.min(), test.log_yield.max()
    ax[0].plot([lo_, hi_], [lo_, hi_], color="k", lw=.8)
    ax[0].set(xlabel="actual log yield", ylabel="predicted log yield", title=f"{best}: hold-out")
    ax[1].hist(test.log_yield - preds[best], bins=50, color=C2)
    ax[1].set(xlabel="residual (log)", title="Residuals")
    fig.tight_layout(); fig.savefig(fig_dir / "fig6_pred_vs_actual.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    lab = {"rain_z": "rainfall", "log_fert": "fertilizer/ha", "log_pest": "pesticide/ha",
           "log_area": "area", "Crop_Year": "year", "Crop": "crop", "Season": "season", "State": "state"}
    ax[0].barh([lab[k] for k in imp.index][::-1], imp.values[::-1], color=C3)
    ax[0].set(xlabel="drop in hold-out R² when shuffled", title="Permutation importance")
    ax[1].plot(res["pdp"]["rain_mm"], res["pdp"]["pct_change"], "o-", color=C1)
    ax[1].set(xlabel="annual rainfall (mm)", ylabel="% change in predicted yield", title="Partial dependence")
    fig.tight_layout(); fig.savefig(fig_dir / "fig7_importance_pdp.png", dpi=200); plt.close(fig)

    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7, 1.7)); ax.axis("off")
    steps = ["Raw CSV", "Clean &\nvalidate", "Feature\nengineering", "Preregistered\nregression", "Model\nselection (CV)",
             "Hold-out\ntest", "Explain &\nreport"]
    for i, t in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i * 1.0 + .05, .25), .82, .5, boxstyle="round,pad=0.02", fc=C1 if i % 2 == 0 else C3, ec="none"))
        ax.text(i + .46, .5, t, ha="center", va="center", color="white", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1.04, .5), xytext=(i + .9, .5), arrowprops=dict(arrowstyle="->", color="k"))
    ax.set_xlim(0, 7.1); ax.set_ylim(0, 1)
    fig.savefig(fig_dir / "fig1_workflow.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    return res


def main():
    raw, src = load_raw()
    df, log = clean(raw)
    (ROOT / "data" / "interim").mkdir(exist_ok=True)
    (ROOT / "data" / "processed").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "processed" / "crop_yield_clean.csv", index=False)
    res = run(df, src, ROOT / "report" / "figures")
    res["cleaning"] = log
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(res, indent=2))
    print(f"data source: {src} | rows: {log['rows_final']} | best model: {res['best_model']}")
    return res


if __name__ == "__main__":
    main()
