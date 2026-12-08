"""Reproduce the short peer-assessed bank-churn analyses for courses 2–4.

Run from the repository root: python course234_analysis.py
The script verifies the public teaching CSV before computing every result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "churn.csv"
SOURCE = "https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv"
SHA256 = "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"
if not DATA.exists():
    with urlopen(SOURCE, timeout=60) as response:
        DATA.write_bytes(response.read())
assert hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA256
df = pd.read_csv(DATA)
assert df.shape == (10_000, 14)
required = ["Age", "CreditScore", "Tenure", "Balance", "NumOfProducts",
            "IsActiveMember", "EstimatedSalary", "Exited", "Gender", "Geography"]
assert df[required].isna().sum().sum() == 0
assert df.CustomerId.is_unique

out: dict[str, object] = {"source": SOURCE, "sha256": SHA256, "n": len(df)}

# Course 2: ANOVA with a three-level predictor, followed by Tukey HSD.
df["ProductGroup"] = np.select(
    [df.NumOfProducts == 1, df.NumOfProducts == 2, df.NumOfProducts >= 3],
    ["One", "Two", "Three or four"], default="Unknown")
anova_model = smf.ols("Age ~ C(ProductGroup)", data=df).fit()
anova_table = stats.f_oneway(*(g.Age.to_numpy() for _, g in df.groupby("ProductGroup")))
tukey = pairwise_tukeyhsd(df.Age, df.ProductGroup)
out["anova"] = {
    "groups": df.groupby("ProductGroup").Age.agg(["count", "mean", "std"]).round(4).to_dict("index"),
    "f": float(anova_table.statistic), "p": float(anova_table.pvalue),
    "df_between": 2, "df_within": len(df) - 3,
    "tukey": str(tukey), "r2": float(anova_model.rsquared),
}

# Course 2: chi-square on the original binary response and activity flag.
activity_table = pd.crosstab(df.IsActiveMember, df.Exited)
chi = stats.chi2_contingency(activity_table, correction=False)
out["chi_square"] = {
    "table": activity_table.to_dict("index"), "chi2": float(chi.statistic),
    "df": int(chi.dof), "p": float(chi.pvalue),
    "exit_rate_by_activity": df.groupby("IsActiveMember").Exited.mean().to_dict(),
}

# Course 2: two quantitative measures for the Pearson exercise.
cor = stats.pearsonr(df.Age, df.Balance)
out["pearson"] = {"r": float(cor.statistic), "p": float(cor.pvalue),
                  "r_squared": float(cor.statistic**2), "n": len(df),
                  "age_mean": float(df.Age.mean()),
                  "balance_mean": float(df.Balance.mean())}

# Course 2: stratified correlations of Age and Exited by activity status.
# With a binary outcome, Pearson's r is the point-biserial correlation.
df["Age10Center"] = (df.Age - df.Age.mean()) / 10
strata = {}
for activity, group in df.groupby("IsActiveMember"):
    result = stats.pearsonr(group.Age, group.Exited)
    strata[int(activity)] = {"n": len(group), "r": float(result.statistic),
                             "p": float(result.pvalue),
                             "exit_rate": float(group.Exited.mean())}
z_diff = (np.arctanh(strata[0]["r"]) - np.arctanh(strata[1]["r"])) / np.sqrt(
    1/(strata[0]["n"]-3) + 1/(strata[1]["n"]-3))
out["moderator"] = {"strata": strata, "fisher_z": float(z_diff),
                    "difference_p": float(2*stats.norm.sf(abs(z_diff)))}

# Course 3: the response Balance is quantitative for OLS assignments.
df["AgeCenter"] = df.Age - df.Age.mean()
df["CreditScore100"] = df.CreditScore / 100
df["Balance100k"] = df.Balance / 100_000
simple = smf.ols("Balance ~ AgeCenter", data=df).fit()
multiple = smf.ols(
    "Balance ~ AgeCenter + CreditScore + Tenure + EstimatedSalary + C(Geography)",
    data=df).fit()
age_steps = {"Age only": float(simple.params["AgeCenter"])}
for term in ["CreditScore", "Tenure", "EstimatedSalary", "C(Geography)"]:
    fit_step = smf.ols(f"Balance ~ AgeCenter + {term}", data=df).fit()
    age_steps[f"Age plus {term}"] = float(fit_step.params["AgeCenter"])
logistic = smf.logit(
    "Exited ~ Age10Center + CreditScore100 + Tenure + Balance100k + C(ProductGroup) + IsActiveMember",
    data=df).fit(disp=False)
age_only = smf.logit("Exited ~ Age10Center", data=df).fit(disp=False)
out["writing"] = {
    "sample_n": len(df), "exit_count": int(df.Exited.sum()),
    "balance_mean": float(df.Balance.mean()), "age_mean": float(df.Age.mean()),
    "fields": required,
}
out["simple_linear"] = {
    "centered_age_mean": float(df.AgeCenter.mean()),
    "coefficients": simple.params.to_dict(), "pvalues": simple.pvalues.to_dict(),
    "r2": float(simple.rsquared), "n": int(simple.nobs),
}
out["multiple_linear"] = {
    "coefficients": multiple.params.to_dict(), "pvalues": multiple.pvalues.to_dict(),
    "r2": float(multiple.rsquared), "adjusted_r2": float(multiple.rsquared_adj),
    "n": int(multiple.nobs), "age_coefficients_by_model": age_steps,
}
out["logistic"] = {
    "coefficients": logistic.params.to_dict(), "pvalues": logistic.pvalues.to_dict(),
    "odds_ratios": np.exp(logistic.params).to_dict(),
    "odds_ratio_ci_lower": np.exp(logistic.conf_int()[0]).to_dict(),
    "odds_ratio_ci_upper": np.exp(logistic.conf_int()[1]).to_dict(),
    "unadjusted_age_or": float(np.exp(age_only.params["Age10Center"])),
    "pseudo_r2": float(logistic.prsquared), "n": int(logistic.nobs),
}

# Required course 3 diagnostics for the multiple linear regression.
figures = ROOT / "course3" / "figures"
figures.mkdir(parents=True, exist_ok=True)
standardized_resid = multiple.get_influence().resid_studentized_internal
leverage = multiple.get_influence().hat_matrix_diag
fig, ax = plt.subplots(figsize=(6, 4))
stats.probplot(standardized_resid, dist="norm", plot=ax)
ax.set_title("Normal Q–Q plot of standardized residuals")
fig.tight_layout()
fig.savefig(figures / "qq_plot.png", dpi=160)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(multiple.fittedvalues, standardized_resid, s=8, alpha=.25)
ax.axhline(0, color="black", linewidth=1)
ax.axhline(3, color="red", linestyle="--", linewidth=1)
ax.axhline(-3, color="red", linestyle="--", linewidth=1)
ax.set(xlabel="Fitted balance", ylabel="Standardized residual",
       title="Residuals by fitted value")
fig.tight_layout()
fig.savefig(figures / "standardized_residuals.png", dpi=160)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(leverage, standardized_resid, s=8, alpha=.25)
ax.axvline(2*len(multiple.params)/len(df), color="red", linestyle="--", linewidth=1)
ax.set(xlabel="Leverage", ylabel="Standardized residual",
       title="Leverage versus residual")
fig.tight_layout()
fig.savefig(figures / "leverage.png", dpi=160)
plt.close(fig)
out["multiple_linear"]["diagnostics"] = {
    "std_resid_abs_gt_3": int(np.sum(np.abs(standardized_resid) > 3)),
    "leverage_gt_2p_n": int(np.sum(leverage > 2*len(multiple.params)/len(df))),
    "max_leverage": float(leverage.max()),
}

# Course 4: same stratified holdout is used for both classifiers.
features = ["Age", "CreditScore", "Tenure", "Balance", "NumOfProducts",
            "IsActiveMember", "EstimatedSalary"]
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df.Exited, test_size=.25, stratify=df.Exited, random_state=42)
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42)
tree.fit(X_train, y_train)
forest = RandomForestClassifier(n_estimators=200, max_depth=6,
                                min_samples_leaf=30, random_state=42, n_jobs=-1)
forest.fit(X_train, y_train)
for name, model in [("tree", tree), ("forest", forest)]:
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= .5).astype(int)
    out[name] = {
        "train_n": len(y_train), "test_n": len(y_test),
        "auc": float(roc_auc_score(y_test, prob)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "confusion": confusion_matrix(y_test, pred).tolist(),
        "feature_importance": dict(zip(features, model.feature_importances_.tolist())),
    }
out["tree"]["rules"] = export_text(tree, feature_names=features, decimals=2)

# Course 4: LassoCV predicts a quantitative outcome (Balance), with scaling
# learned inside each cross-validation fold of the training split.
lasso_features = ["Age", "CreditScore", "Tenure", "EstimatedSalary",
                  "NumOfProducts", "IsActiveMember", "Exited"]
L_train, L_test, b_train, b_test = train_test_split(
    df[lasso_features], df.Balance, test_size=.25, random_state=42)
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42,
                                                max_iter=20_000, n_jobs=-1))
lasso.fit(L_train, b_train)
out["lasso"] = {
    "train_n": len(b_train), "test_n": len(b_test),
    "alpha": float(lasso[-1].alpha_),
    "coefficients": dict(zip(lasso_features, lasso[-1].coef_.tolist())),
    "test_r2": float(r2_score(b_test, lasso.predict(L_test))),
    "test_mae": float(np.mean(np.abs(b_test - lasso.predict(L_test)))),
}

# Course 4: cluster quantitative features; Exited is held out of clustering
# and used only for a descriptive comparison after fitting.
cluster_features = ["Age", "CreditScore", "Tenure", "Balance", "EstimatedSalary"]
scaler = StandardScaler()
Z = scaler.fit_transform(df[cluster_features])
inertias = {}
for k in (2, 3, 4, 5):
    inertias[k] = float(KMeans(n_clusters=k, random_state=42, n_init=10).fit(Z).inertia_)
km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Z)
clustered = df.copy()
clustered["cluster"] = km.labels_
out["kmeans"] = {
    "n": len(df), "k": 3, "inertias": inertias,
    "sizes": clustered.cluster.value_counts().sort_index().to_dict(),
    "means": clustered.groupby("cluster")[cluster_features + ["Exited"]]
                       .mean().round(4).to_dict("index"),
}

def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value

(ROOT / "course234_results.json").write_text(
    json.dumps(clean(out), indent=2, allow_nan=False), encoding="utf-8")
print("Wrote course234_results.json")
