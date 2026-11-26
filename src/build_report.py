"""Builds report/Capstone_Research_Report.pdf from results/results.json (numbers are never typed by hand)."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
GREEN, NAVY = colors.HexColor("#1f6f50"), colors.HexColor("#1d3b53")
R = json.loads((ROOT / "results" / "results.json").read_text())
SYN = R["data_source"] == "synthetic"

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14.2,
                      alignment=TA_JUSTIFY, spaceAfter=7)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=NAVY,
                    spaceBefore=12, spaceAfter=7, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=GREEN,
                    spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, alignment=0)
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
banner = ParagraphStyle("banner", parent=body, fontSize=9.5, textColor=colors.HexColor("#7a1f1f"),
                        backColor=colors.HexColor("#fdeaea"), borderPadding=6, leading=13, alignment=0)

P = lambda t, s=body: Paragraph(t, s)
fmt = lambda x, d=3: f"{x:.{d}f}"
pct = lambda x, d=1: f"{100 * x:.{d}f}%"


def fig(name, w, caption):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / name).size
    return KeepTogether([Image(str(FIG / name), width=w * cm, height=w * cm * ih / iw), P(caption, cap), Spacer(1, 6)])


def table(rows, widths, header=True):
    data = [[P(escape(str(c)), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b8c4cc")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f2f6f4")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 8)]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "Annual Rainfall and Crop Yield in India - Data Science Capstone")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()


# ------------------------------------------------------------ numbers/logic
o, q, cv, ho, sp = R["ols"], R["quad"], R["cv"], R["holdout"], R["spearman_within_crop"]
ar, ai, rob = R["ablation_rain"], R["ablation_inputs"], R["robustness"]
best = R["best_model"]
bh = min([n for n in R["holdout"] if n != "Crop-mean baseline"], key=lambda n: R["holdout"][n]["rmse_log"])
base = ho["Crop-mean baseline"]
gain = 1 - ho[best]["rmse_log"] / base["rmse_log"]
reject = o["p"] < 0.05
ok2 = q["coef"] < 0 and q["p"] < 0.05
ok3 = ar["delta_r2_ci"][0] > 0
sup = lambda b: "Supported" if b else "Not supported"
pv = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
signs = {"positive" if r_["coef"] > 0 else "negative" for r_ in rob}
consistent = len(signs) == 1 and all(r_["p"] < 0.05 for r_ in rob) == reject
imp = R["perm_importance"]
names = {"rain_z": "rainfall", "log_fert": "fertilizer/ha", "log_pest": "pesticide/ha", "log_area": "area",
         "Crop_Year": "year", "Crop": "crop", "Season": "season", "State": "state"}
top = [names[k] for k in list(imp)[:3]]
d = R["describe"]
cl = R["cleaning"]; sc = R["split"]; e = R["eda"]
direction = "positive" if o["coef"] > 0 else "negative"
nspec = len(rob)
nsig = sum(r_["p"] < 0.05 for r_ in rob)
npos = sum(r_["coef"] > 0 for r_ in rob)
fragile = reject and (nsig < nspec or npos not in (0, nspec))
heavy = d["Yield"]["mean"] > 5 * d["Yield"]["50%"]
pr2 = lambda x: "less than 0.01%" if x < 1e-4 else pct(x, 2)
usc = R.get("unit_scale_crops", {"crops": [], "top5": {}})
sd_mm = o["rain_sd_mm"]
clt = R["cluster"]["type"]

story = []
# ------------------------------------------------------------------- cover
story += [Spacer(1, 3.2 * cm), P("DATA SCIENCE CAPSTONE - RESEARCH REPORT", ParagraphStyle("t0", parent=body, fontSize=10, textColor=GREEN, alignment=0)),
          P("Is Annual Rainfall Associated with Crop Yield in India?", ParagraphStyle("t1", parent=h1, fontSize=26, leading=31, spaceBefore=6)),
          P("A reproducible regression and predictive-modelling study of crops, states and seasons, 1997-2020",
            ParagraphStyle("t2", parent=body, fontSize=13, leading=17, alignment=0, textColor=colors.HexColor("#444444"))),
          Spacer(1, 1.2 * cm),
          P("<b>Author:</b> Kiruthiga &nbsp;|&nbsp; B.Tech Artificial Intelligence and Data Science, SKCET, Coimbatore<br/>"
            "<b>Programme:</b> Data Science with Python and R internship, RAB Tech Academy<br/>"
            "<b>Related work:</b> Task 1 - Rainfall and Crop Yield Preregistration<br/>"
            "<b>Repository:</b> github.com/kiruthigar2008/rainfall-crop-yield-capstone", small), Spacer(1, 1 * cm)]
if SYN:
    story += [P("<b>NOTICE - SYNTHETIC DEMONSTRATION RUN.</b> The numbers in this version come from a synthetic dataset that "
                "reproduces the schema of the Kaggle file crop_yield.csv, because the real file was not available when this "
                "document was generated. Re-run <font name='Courier'>python run_all.py</font> with the real file placed in "
                "<font name='Courier'>data/raw/</font>; this notice disappears and every figure, table and number is regenerated "
                "from the real data. Do not submit conclusions from this version as real findings.", banner)]
story.append(PageBreak())

# ---------------------------------------------------------------- abstract
story += [P("Abstract", h1),
          P(f"<b>Background.</b> Rainfall is the main natural driver of rain-fed agriculture in India, yet its adjusted association with yield "
            f"varies across crops, regions and seasons. <b>Question.</b> Task 1 preregistered the question of whether annual rainfall is associated with crop "
            f"yield after adjusting for crop, state, season and crop year (H0: no association; H1: a non-zero association). This capstone carries that preregistration "
            f"through the real-data analysis and adds a predictive-modelling workflow. <b>Data and methods.</b> We analysed {cl['rows_final']:,} crop-state-season-year records "
            f"({e['n_states']} states, {e['n_crops']} crops, {sc['year_min']}-{sc['year_max']}). The preregistered multiple linear regression of crop yield on standardised annual rainfall, adjusted for crop, state, season "
            f"and crop year with {clt}-clustered standard errors, was followed by {nspec - 1} sensitivity analyses and a comparison of four predictive models using state-grouped cross-validation and a hold-out of "
            f"{sc['test_from_year']}-{sc['year_max']}. <b>Results.</b> A one-standard-deviation increase in annual rainfall (about {sd_mm:.0f} mm) was associated with a yield that was {abs(o['coef']):.2f} t/ha "
            f"{'higher' if o['coef'] > 0 else 'lower'} ({abs(o['pct_of_mean']):.1f}% of mean yield; coefficient {fmt(o['coef'], 3)}, 95% CI {fmt(o['ci_low'], 3)} to {fmt(o['ci_high'], 3)}, {pv(o['p'])}); "
            f"H0 is {'rejected' if reject else 'not rejected'}. Rainfall explains {pr2(o['partial_r2'])} of additional variance beyond the adjustment variables. The best predictive model "
            f"({best}) reached a hold-out R-squared of {fmt(ho[best]['r2'])} and reduced RMSE by {pct(gain)} relative to a crop-mean baseline; removing rainfall changed hold-out R-squared "
            f"by {fmt(ar['delta_r2'], 4)} (95% CI {fmt(ar['delta_r2_ci'][0], 4)} to {fmt(ar['delta_r2_ci'][1], 4)}). <b>Implications.</b> The association is "
            f"{('statistically detectable in the preregistered model, but it is not robust: ' + str(nsig) + ' of ' + str(nspec) + ' analyses reach p < 0.05 and the effect disappears when extreme yields are trimmed') if fragile else ('statistically detectable and stable across the sensitivity analyses, though small relative to crop and state differences' if reject else 'not distinguishable from zero in this adjusted model')}; the findings are associational "
            f"and should be treated as weak evidence that supports crop- and region-specific rainfall-risk planning rather than a single national rule.", body),
          P("<b>Keywords:</b> rainfall, crop yield, preregistration, multiple linear regression, robustness checks, gradient boosting, reproducible research", small)]

# ------------------------------------------------------------- 1 introduction
story += [P("1. Introduction", h1),
          P("A large share of Indian cropland depends on monsoon rainfall, so year-to-year rainfall variation translates directly into farm income risk. "
            "Understanding how strongly annual rainfall is associated with yield, once structural differences between crops, states and seasons are removed, "
            "matters for crop insurance, input planning and drought-response policy."),
          P("This capstone continues <b>Task 1: Research Preregistration</b>. Task 1 defined the research question, population, exposure (annual rainfall), comparator, outcome (crop yield) "
            "and observation period (1997-2020), specified the adjustment variables (crop, state, season and crop year), and documented data-cleaning rules, exclusion criteria, testing procedure, "
            "effect-size reporting and robustness checks <i>before</i> any outcome analysis. Task 1 also built a reproducible repository, a software lockfile and a synthetic-data pipeline "
            "validated by automated tests. No real-data conclusion was drawn in Task 1; this report supplies it (Figure 1)."),
          P("<b>Research question.</b> Is annual rainfall associated with crop yield across Indian crops, states and seasons after adjusting for crop, state, season and crop year, "
            "and does rainfall improve the prediction of yield in future years?"),
          P("<b>Hypotheses.</b> H0 and H1 are the preregistered hypotheses from Task 1; H2 and H3 are additional capstone hypotheses."),
          *table([["ID", "Hypothesis", "Decision rule"],
                  ["H0 (Task 1)", "Annual rainfall has no adjusted association with crop yield.", "Two-sided test at alpha = 0.05: fail to reject H0 if p >= 0.05."],
                  ["H1 (Task 1)", "Annual rainfall has a non-zero adjusted association with crop yield.", "Two-sided test at alpha = 0.05: reject H0 if p < 0.05."],
                  ["H2 (capstone)", "The rainfall response is non-linear, with diminishing returns.", "Quadratic rainfall term is negative with p < 0.05."],
                  ["H3 (capstone)", "Rainfall improves out-of-sample prediction of yield.", "Bootstrap 95% CI of the hold-out R-squared gain from including rainfall excludes 0."]],
                 [2.4, 7.6, 7.0]),
          fig("fig1_workflow.png", 16.5, "Figure 1. End-to-end workflow implemented in the repository (src/pipeline.py).")]

# ------------------------------------------------------------- 2 literature
story += [P("2. Literature Background", h1),
          P("<b>Weather and yield.</b> Large-scale studies show that climate and weather variables explain a substantial share of yield variation and that responses differ by crop and region "
            "(Lobell, Schlenker and Costa-Roberts, 2011). This motivates adjusting for crop and state before interpreting any rainfall coefficient."),
          P("<b>Non-linear response.</b> Yield responses to a limiting resource are typically concave, with diminishing returns (Mitscherlich, 1909); excess rainfall can also reduce yield through waterlogging. "
            "H2 tests this with a quadratic term."),
          P("<b>Machine learning for yield.</b> Random forests (Breiman, 2001) and gradient boosting (Friedman, 2001) are standard tools for tabular yield prediction; Jeong et al. (2016) "
            "showed that random forests can outperform multiple linear regression for global and regional yield prediction. Regularised linear models (Hoerl and Kennard, 1970) remain strong baselines."),
          P("<b>Validation strategy.</b> Random K-fold cross-validation overstates accuracy for data with spatial and temporal structure (Roberts et al., 2017). We therefore hold out entire states "
            "during model selection and test on future years."),
          P("<b>Preregistration.</b> Specifying hypotheses, models and robustness checks before seeing outcome data limits analytic flexibility (Nosek et al., 2018). The primary analysis "
            "in this report follows the Task 1 specification, and everything else is labelled as additional or exploratory."),
          P("<b>Gap addressed.</b> The report keeps <i>inference</i> (the preregistered rainfall association) separate from <i>prediction</i> (hold-out accuracy), and quantifies how much "
            "rainfall adds beyond crop, state, season and year.")]

# ------------------------------------------------------------- 3 data & methods
story += [P("3. Data and Methodology", h1), P("3.1 Data", h2),
          P(f"The dataset follows the schema of <i>Crop Yield in Indian States</i> (Crop, Crop_Year, Season, State, Area, Production, Annual_Rainfall, Fertilizer, Pesticide, Yield). "
            f"Area is in hectares, Production in tonnes, Annual_Rainfall in millimetres, Fertilizer and Pesticide in total kilograms and Yield in tonnes per hectare. "
            f"Fertilizer and pesticide intensity are derived as total input divided by area (kg/ha). After cleaning, the analysis sample contains {cl['rows_final']:,} records from "
            f"{e['n_states']} states, {e['n_crops']} crops and {e['n_seasons']} seasons."),
          KeepTogether([*table([["Variable", "Mean", "Median", "Std. dev.", "Min", "Max"]] +
                 [[lab, f"{d[k]['mean']:,.2f}", f"{d[k]['50%']:,.2f}", f"{d[k]['std']:,.2f}", f"{d[k]['min']:,.2f}", f"{d[k]['max']:,.2f}"]
                  for k, lab in [("Yield", "Yield (t/ha)"), ("Annual_Rainfall", "Annual rainfall (mm)"), ("fert_per_ha", "Fertilizer (kg/ha)"),
                                 ("pest_per_ha", "Pesticide (kg/ha)"), ("Area", "Area (ha)")]],
                 [4.6, 2.4, 2.4, 2.4, 2.4, 2.8]),
                 P("Table 1. Descriptive statistics of the analysis sample.", cap)]), Spacer(1, 6),
          P("3.2 Cleaning and feature engineering", h2),
          P(f"The cleaning rules mirror the Task 1 pipeline tests: required columns are checked, text fields are trimmed, exact duplicates removed ({cl['rows_raw'] - cl['after_dedup']} rows), "
            f"records with missing values or invalid values (non-positive area, yield, fertilizer or rainfall) dropped ({cl['after_dedup'] - cl['after_validity']} rows), and the input data are never modified in place. "
            f"Within-crop outliers on log yield (robust z-score above 5) were removed ({cl['outliers_removed']} rows) and fertilizer and pesticide intensities were winsorised at the 0.5th and 99.5th percentiles. "
            f"The preregistered outcome is crop yield in t/ha; log yield is used only in a sensitivity analysis and in the predictive models, where it stabilises the very large differences between crops. The main predictor, annual rainfall, is standardised (z-score: mean 0, standard deviation 1), so its coefficient is the change in yield for a one-standard-deviation increase in rainfall."),
          P("3.3 Preregistered inference", h2),
          P(f"The primary model follows the Task 1 preregistration: a multiple linear regression of crop yield (t/ha) on standardised annual rainfall, with crop, state and season as categorical adjustment variables and crop year as a numeric adjustment variable. "
            f"Standard errors are clustered by State-Year, which is used here because the sample contains {R['cluster']['n_clusters']:,} {clt} clusters "
            f"(the code falls back to State clustering only when fewer than 30 State-Year clusters exist). H0 (no adjusted association) is tested with a two-sided test at the 5% significance level. "
            f"Effect sizes reported are the coefficient (t/ha per one standard deviation of rainfall, about {sd_mm:.0f} mm) with its 95% confidence interval, the coefficient as a percentage of mean yield, "
            f"the standardised coefficient and the incremental R-squared (partial R-squared) of rainfall."),
          P("3.4 Robustness checks", h2),
          P("Table 2 reports the preregistered analysis (row 1) and sensitivity analyses. Row 2 uses HC3 heteroskedasticity-robust standard errors (an additional sensitivity analysis only, not the primary method), row 3 State-clustered standard errors, "
            "row 4 a log-yield outcome, row 5 extra fertilizer, pesticide and area controls, row 6 trims the top and bottom 1% of yield, and row 7 excludes the final, partial year. "
            "Where present, row 8 is a post-hoc exploratory check that excludes crops recorded on a very different yield scale; it was not preregistered. A quadratic rainfall term tests H2."),
          P("3.5 Predictive modelling and validation", h2),
          P(f"Records from {sc['year_min']} to {sc['test_from_year'] - 1} form the training period ({sc['train_rows']:,} rows); {sc['test_from_year']} to {sc['year_max']} is a hold-out set "
            f"({sc['test_rows']:,} rows) used once for final evaluation. Model selection uses five-fold cross-validation grouped by state within the training period, so each validation fold contains "
            f"states the model has not seen. Candidates are a crop-mean baseline, ridge regression, random forest and histogram gradient boosting, all using rainfall, fertilizer, pesticide, area, year, crop, season and state. "
            f"Metrics are R-squared and RMSE on log yield and the median absolute percentage error (MdAPE) on the original scale. To test H3, the selected model is refitted without rainfall and the hold-out R-squared "
            f"gain is bootstrapped (300 resamples). A second, exploratory ablation removes fertilizer and pesticide. Preprocessing is fitted inside each pipeline, hold-out years never inform model choice, and the random seed is fixed (42).")]

# ------------------------------------------------------------- 4 EDA
story += [P("4. Exploratory Analysis", h1),
          P(f"Yield is strongly right-skewed because crops differ by orders of magnitude (Figure 2); the log transform makes it far more symmetric. Pooled across crops, the Spearman correlation between "
            f"annual rainfall and yield is {fmt(R['spearman_overall']['rho'])}, but pooled correlations are confounded by crop and state mix. Within the {sp['n_crops']} crops with at least 100 records, the median "
            f"Spearman correlation is {fmt(sp['median'])} and {pct(sp['share_positive'], 0)} of crops show a positive sign (Figure 3)."),
          fig("fig2_yield_distribution.png", 15, "Figure 2. Distribution of yield, raw (left) and logged (right)."),
          fig("fig3_rainfall_vs_yield.png", 15, "Figure 3. Annual rainfall versus yield, pooled (left) and after removing crop-state means (right)."),
          fig("fig4_correlation.png", 9, "Figure 4. Correlation matrix of the modelling variables.")]

# ------------------------------------------------------------- 5 results
story += [PageBreak(), P("5. Results", h1), P("5.1 Preregistered analysis (H0 and H1)", h2),
          P(f"In the preregistered model (n = {o['n']:,}; {clt}-clustered standard errors), the coefficient on standardised annual rainfall is {fmt(o['coef'], 3)} t/ha per standard deviation "
            f"(about {sd_mm:.0f} mm; 95% CI {fmt(o['ci_low'], 3)} to {fmt(o['ci_high'], 3)}; {pv(o['p'])}). "
            f"The association is {direction}: a one-standard-deviation increase in rainfall is associated with {abs(o['coef']):.2f} t/ha {'higher' if o['coef'] > 0 else 'lower'} yield "
            f"({abs(o['pct_of_mean']):.1f}% of the mean yield of {d['Yield']['mean']:.2f} t/ha), holding crop, state, season and crop year fixed. The two-sided p-value is {'below' if reject else 'not below'} 0.05, so "
            f"<b>H0 is {'rejected in favour of H1' if reject else 'not rejected'}</b>. The standardised coefficient is {fmt(o['std_beta'], 3)} and rainfall adds {pr2(o['partial_r2'])} of explained variance beyond the adjustment variables "
            f"(full-model R-squared {fmt(o['r2'])}), so the association is {'statistically detectable in this specification but tiny compared with crop and state differences' if reject else 'too weak to distinguish from zero'}. "
            f"The quadratic term is {fmt(q['coef'], 4)} ({pv(q['p'])}), so H2 is {'supported' if ok2 else 'not supported'}."),
          P("5.2 Robustness checks", h2),
          *table([["Specification", "Outcome", "Coef. per 1 SD rainfall", "95% CI", "p-value", "n"]] +
                 [[r_["name"], r_["outcome"], fmt(r_["coef"], 3), f"{fmt(r_['ci_low'], 3)} to {fmt(r_['ci_high'], 3)}", "<0.001" if r_["p"] < 0.001 else f"{r_['p']:.3f}",
                   f"{r_['n']:,}"] for r_ in rob],
                 [5.6, 2.3, 2.5, 3.2, 1.6, 1.8]),
          P(f"Table 2. Preregistered analysis (row 1) and sensitivity analyses (rows 2-{nspec}). Coefficients are in t/ha per standard deviation of rainfall, except row 4 (log-yield units).", cap), Spacer(1, 6),
          P(f"{nsig} of {nspec} specifications give p < 0.05 and {npos} of {nspec} give a positive coefficient. "
            + ("The preregistered result is therefore <b>sensitive to specification</b>: it is reported as the preregistered outcome, but it should not be read as strong evidence of a rainfall effect. "
               if fragile else ("The conclusion about H0 is the same in every specification. " if reject or nsig == 0 else "The conclusion about H0 depends on the specification. "))
            + ("The raw yield variable is highly skewed (mean {:.1f} t/ha against a median of {:.2f} t/ha), because a few crops are recorded on a very different scale (largest median yields: {}). "
               "A small number of extreme values can therefore dominate a regression on raw yield, which is the likely reason that trimming the extremes or taking logs changes the result.".format(
                   d["Yield"]["mean"], d["Yield"]["50%"], ", ".join(f"{k} {v:,.0f}" for k, v in list(usc["top5"].items())[:3])) if heavy else "")),
          P("5.3 Predictive performance", h2),
          *table([["Model", "CV R-sq", "CV RMSE", "Hold-out R-sq", "Hold-out RMSE", "Hold-out MdAPE"]] +
                 [[n + (" (selected)" if n == best else ""), fmt(cv[n]["r2"]), fmt(cv[n]["rmse_log"]), fmt(ho[n]["r2"]), fmt(ho[n]["rmse_log"]), pct(ho[n]["mdape"])]
                  for n in ["Crop-mean baseline", "Ridge regression", "Random forest", "Gradient boosting"]],
                 [4.4, 2.2, 2.2, 2.6, 2.8, 2.8]),
          P("Table 3. State-grouped cross-validation (training period) and hold-out results. R-sq and RMSE are on log yield.", cap), Spacer(1, 6),
          P(f"{best} was selected by cross-validation RMSE and reached a hold-out R-squared of {fmt(ho[best]['r2'])}, a {pct(gain)} reduction in RMSE relative to the crop-mean baseline, "
            f"with a median absolute percentage error of {pct(ho[best]['mdape'])}. Because crop identity alone explains most of the variance of log yield (baseline R-squared {fmt(base['r2'])}), "
            f"the improvement over the baseline is the more informative number."
            + (f" Note that {bh} achieved the best hold-out result (R-squared {fmt(ho[bh]['r2'])}, MdAPE {pct(ho[bh]['mdape'])}) even though it was not chosen by state-grouped cross-validation; the two criteria answer different questions (unseen states versus future years)." if bh != best else "")),
          fig("fig5_model_comparison.png", 12.5, "Figure 5. R-squared by model under state-grouped cross-validation and on the hold-out years."),
          fig("fig6_pred_vs_actual.png", 15, "Figure 6. Hold-out predictions versus actual log yield (left) and residual distribution (right)."),
          P("5.4 Does rainfall improve prediction? (H3)", h2),
          *table([["Specification", "Hold-out R-sq", "Hold-out RMSE", "MdAPE"],
                  ["With rainfall (full model)", fmt(ar["with"]["r2"], 4), fmt(ar["with"]["rmse_log"], 4), pct(ar["with"]["mdape"])],
                  ["Without rainfall", fmt(ar["without"]["r2"], 4), fmt(ar["without"]["rmse_log"], 4), pct(ar["without"]["mdape"])],
                  ["Without fertilizer and pesticide (exploratory)", fmt(ai["without"]["r2"], 4), fmt(ai["without"]["rmse_log"], 4), pct(ai["without"]["mdape"])]],
                 [7.4, 3.2, 3.2, 3.2]),
          P("Table 4. Ablation of rainfall and of the agronomic inputs for the selected model.", cap), Spacer(1, 6),
          P(f"Including rainfall changes hold-out R-squared by {fmt(ar['delta_r2'], 4)} (bootstrap 95% CI {fmt(ar['delta_r2_ci'][0], 4)} to {fmt(ar['delta_r2_ci'][1], 4)}), so H3 is "
            f"<b>{sup(ok3).lower()}</b>. {'Rainfall carries predictive information beyond crop, state and year, although the gain is small in absolute terms.' if ok3 else 'Once crop, state and year are known, rainfall adds little extra predictive power.'} "
            f"In the exploratory ablation, removing fertilizer and pesticide changes hold-out R-squared by {fmt(ai['delta_r2'], 4)} (95% CI {fmt(ai['delta_r2_ci'][0], 4)} to {fmt(ai['delta_r2_ci'][1], 4)})."),
          P("5.5 Explaining the model", h2),
          P(f"Permutation importance (Figure 7, left) ranks {top[0]}, {top[1]} and {top[2]} as the most influential features on the hold-out years. The partial-dependence curve (right) shows the average predicted yield "
            f"change as rainfall moves from {R['pdp']['rain_mm'][0]:.0f} mm to {R['pdp']['rain_mm'][-1]:.0f} mm (5th to 95th percentile): {R['pdp']['pct_change'][-1]:.1f}%."),
          fig("fig7_importance_pdp.png", 15, "Figure 7. Permutation importance (left) and partial dependence of predicted yield on annual rainfall (right)."),
          *table([["Hypothesis", "Result", "Evidence"],
                  ["H0 / H1 (Task 1)", "H0 rejected" if reject else "H0 not rejected", f"Coefficient {fmt(o['coef'], 3)} t/ha per SD, 95% CI {fmt(o['ci_low'], 3)} to {fmt(o['ci_high'], 3)}, {pv(o['p'])}"],
                  ["H2 Non-linearity", sup(ok2), f"Quadratic term {fmt(q['coef'], 4)}, {pv(q['p'])}"],
                  ["H3 Better prediction", sup(ok3), f"Delta R-sq {fmt(ar['delta_r2'], 4)}, CI {fmt(ar['delta_r2_ci'][0], 4)} to {fmt(ar['delta_r2_ci'][1], 4)}"]],
                 [4.4, 3.2, 9.4]),
          P("Table 5. Summary of hypotheses.", cap)]

# ------------------------------------------------------------- 6 business
story += [P("6. Business and Policy Implications", h1),
          P(f"<b>1. Crop and state matter far more than annual rainfall.</b> Permutation importance for rainfall is close to zero, and the preregistered rainfall coefficient is {'not robust to sensitivity analyses' if fragile else 'small'}. Annual rainfall alone is therefore a weak basis for pricing or planning; "
            f"rainfall information should be combined with crop- and region-specific information in crop-insurance and early-warning systems."),
          P(f"<b>2. Use the model as a benchmark.</b> With a median error near {pct(ho[best]['mdape'], 0)}, the model can flag districts whose reported yield departs strongly from expectation, supporting audit and drought-response workflows."),
          P("<b>3. Plan inputs by region.</b> Fertilizer and pesticide enter the model as controls and their predictive contribution is reported separately, which helps agricultural departments judge whether input advice should vary with rainfall regime."),
          P("<b>4. Invest in finer data.</b> Rainfall here is an annual state-level figure. Monthly or district-level rainfall, irrigation coverage and soil data would turn this into a decision-grade tool, "
            "which is the clearest route to practical value for rural and smallholder communities."),
          P("<b>5. Communicate uncertainty.</b> Any dashboard built on these models should show prediction intervals and state that the results are associations."),
          P("7. Limitations", h1),
          P("The analysis is observational, so the rainfall coefficient is an association and not a causal effect; irrigation, soil quality, seed variety and prices may confound it. "
            "Raw yield mixes crops recorded in different units and is very heavy-tailed, which makes the preregistered raw-yield regression sensitive to a few extreme values. Annual rainfall hides the timing of rain within the season, which matters biologically. Rainfall varies mainly between state-years, so identification rests on a modest number of independent clusters. "
            "Hyper-parameters were fixed rather than extensively tuned, log-yield predictions are back-transformed without a smearing correction, and the hold-out period is a single block of years. "
            + ("<b>Above all, this version of the report uses synthetic data, so its numerical conclusions are illustrative.</b>" if SYN else "")),
          P("8. Reproducibility and Link to Task 1", h1),
          P("This capstone reuses the Task 1 deliverables: the preregistered question and hypotheses (H0 and H1), the two-sided test at alpha = 0.05, the standardised rainfall predictor, the adjustment set (crop, state, season, crop year), the State-Year clustered standard errors, the folder layout "
            "(raw, interim, processed, notebook, report), the software lockfile and the automated pipeline tests (missing values, invalid values, duplicates, required columns, input preservation). "
            "The full report is rebuilt with one command (python run_all.py), and every number in this document is read from results/results.json."),
          P("9. Conclusion", h1),
          P(f"Across {cl['rows_final']:,} records, the preregistered model shows a {direction} adjusted association of {abs(o['coef']):.2f} t/ha per standard deviation of rainfall, and H0 is {'rejected' if reject else 'not rejected'} at the 5% level ({pv(o['p'])}). "
            f"{'However, the result is not robust: it does not hold under several sensitivity analyses, so the evidence for a rainfall effect is weak.' if fragile else ''} "
            f"Crop and state context dominate predictive accuracy, and rainfall's incremental predictive value is {'measurable but small' if ok3 else 'not distinguishable from zero'}. "
            f"The main contribution is a transparent workflow that executes the preregistered analysis first, tests it for robustness, and then evaluates prediction on unseen years and states."),
          P("References", h1)]
refs = ["Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5-32.",
        "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. <i>Annals of Statistics</i>, 29(5), 1189-1232.",
        "Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), 55-67.",
        "Jeong, J. H., et al. (2016). Random forests for global and regional crop yield predictions. <i>PLoS ONE</i>, 11(6), e0156571.",
        "Lobell, D. B., Schlenker, W., and Costa-Roberts, J. (2011). Climate trends and global crop production since 1980. <i>Science</i>, 333(6042), 616-620.",
        "Mitscherlich, E. A. (1909). Das Gesetz des Minimums und das Gesetz des abnehmenden Bodenertrags. <i>Landwirtschaftliche Jahrbucher</i>, 38, 537-552.",
        "Nosek, B. A., et al. (2018). The preregistration revolution. <i>PNAS</i>, 115(11), 2600-2606.",
        "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. <i>JMLR</i>, 12, 2825-2830.",
        "Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. <i>Ecography</i>, 40(8), 913-929.",
        "Seabold, S., and Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. <i>Proc. 9th Python in Science Conference</i>."]
story += [P(r_, small) for r_ in refs]
story += [PageBreak(), P("Appendix A. Repository Structure and Reproducibility Checklist", h1),
          *table([["Path", "Purpose"],
                  ["data/raw/", "Place the original Kaggle crop_yield.csv here (never edited)."],
                  ["data/synthetic/", "Synthetic stand-in with the same schema and a known rainfall effect."],
                  ["data/processed/", "Cleaned analysis dataset written by the pipeline."],
                  ["src/pipeline.py", "Cleaning, preregistered regression, robustness checks, model selection, hold-out evaluation and figures."],
                  ["src/build_report.py", "Builds this PDF from results/results.json."],
                  ["notebooks/capstone_analysis.ipynb", "Step-by-step narrated notebook for mentor review."],
                  ["tests/test_pipeline.py", "Automated pipeline tests (Task 1 checks plus effect recovery and leakage)."],
                  ["environment/requirements.txt", "Dependency list (lockfile)."],
                  ["run_all.py", "One command: runs the pipeline and rebuilds the PDF report."]], [5.6, 11.4]),
          P("Appendix B. Evaluation Checklist", h1),
          *table([["Capstone requirement", "Where it is addressed"],
                  ["Research question and full predictive workflow", "Sections 1, 3, 5; src/pipeline.py"],
                  ["Abstract", "Page 2"],
                  ["Literature background", "Section 2 and References"],
                  ["Data methodology", "Section 3"],
                  ["Model performance", "Section 5, Tables 3-4, Figures 5-7"],
                  ["Business implications", "Section 6"],
                  ["Complete GitHub repository", "Appendix A and README.md"]], [7, 10])]

out = ROOT / "report" / "Capstone_Research_Report.pdf"
doc = BaseDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title="Is Annual Rainfall Associated with Crop Yield in India?", author="Kiruthiga")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height)], onPage=footer)])
doc.build(story)
print("wrote", out)
