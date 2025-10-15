import os, math, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datetime import datetime
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# helpers
def find_csv(candidates):
    for name in candidates:
        p = os.path.join(".", name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing any of {candidates} in current folder")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def savefig(figdir, fname):
    path = os.path.join(figdir, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path

def month_to_season(m):
    if pd.isna(m): return np.nan
    m = int(m)
    if m in [12,1,2]: return "Winter"
    if m in [3,4,5]: return "Spring"
    if m in [6,7,8]: return "Summer"
    if m in [9,10,11]: return "Autumn"
    return np.nan

def adjusted_r2(r2, n, p):
    return np.nan if (n - p - 1) <= 0 else 1 - (1 - r2) * (n - 1) / (n - p - 1)

# load 
p1 = find_csv(["dataset1 (1).csv","dataset1.csv","Dataset1.csv"])
p2 = find_csv(["dataset2 (1).csv","dataset2.csv","Dataset2.csv"])
d1 = pd.read_csv(p1)
d2 = pd.read_csv(p2)

# clean names
d1.columns = [c.strip() for c in d1.columns]
d2.columns = [c.strip() for c in d2.columns]

# parse datetimes if present
for col in ["start_time","rat_period_start","rat_period_end","sunset_time","time"]:
    if col in d1: d1[col] = pd.to_datetime(d1[col], errors="coerce")
    if col in d2: d2[col] = pd.to_datetime(d2[col], errors="coerce")

# month -> numeric
for df in (d1, d2):
    if "month" in df.columns:
        df["month_num"] = pd.to_numeric(df["month"], errors="coerce")
    else:
        df["month_num"] = np.nan
    if "season" not in df.columns:
        df["season"] = df["month_num"].apply(month_to_season)

# rats_present (heuristic): seconds_after_rat_arrival non-null => rats present
if "seconds_after_rat_arrival" in d1.columns:
    d1["rats_present"] = ~d1["seconds_after_rat_arrival"].isna()
else:
    d1["rats_present"] = np.nan

# outputs
FIGDIR = "figures"
ensure_dir(FIGDIR)

# EDA summaries
d1.describe(include="all").to_csv("eda_dataset1_summary.csv")
d2.describe(include="all").to_csv("eda_dataset2_summary.csv")

#Confidence Interval
ci_target = None
for c in ["bat_landing_to_food","hours_after_sunset","seconds_after_rat_arrival"]:
    if c in d1.columns and pd.api.types.is_numeric_dtype(d1[c]):
        ci_target = c; break
if ci_target is None:
    numcols = [c for c in d1.columns if pd.api.types.is_numeric_dtype(d1[c])]
    ci_target = numcols[0] if numcols else None

ci_info = None
if ci_target is not None:
    arr = d1[ci_target].dropna().values
    if len(arr) >= 3:
        mu = np.mean(arr); s = np.std(arr, ddof=1); n = len(arr); z = 1.96; se = s/np.sqrt(n)
        ci_info = (ci_target, mu, n, mu - z*se, mu + z*se)

#t-test (Week4)
ttest_info = None
if ci_target is not None and "rats_present" in d1.columns:
    a = d1.loc[d1["rats_present"]==True, ci_target].dropna()
    b = d1.loc[d1["rats_present"]==False, ci_target].dropna()
    if len(a)>=3 and len(b)>=3:
        t,p = stats.ttest_ind(a,b,equal_var=False,nan_policy="omit")
        ttest_info = (ci_target, len(a), len(b), t, p)

#Correlation heatmap (Week6)
nums1 = d1.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
if nums1.shape[1] > 1:
    corr = nums1.corr()
    plt.figure(figsize=(8,6))
    plt.imshow(corr, aspect='auto')
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Dataset1 Correlation Heatmap")
    heatmap1 = savefig(FIGDIR, "dataset1_corr.png")
else:
    heatmap1 = None

#Boxplot for outliers
box1 = None
if ci_target is not None and pd.api.types.is_numeric_dtype(d1[ci_target]):
    plt.figure()
    plt.boxplot(d1[ci_target].dropna().values, vert=True)
    plt.title(f"Boxplot of {ci_target} (Dataset1)")
    box1 = savefig(FIGDIR, "dataset1_boxplot_ci_target.png")

# Investigation A: LR on dataset1
# Target preference (continuous behaviour proxy): bat_landing_to_food; else first numeric
yA_name = None
for c in ["bat_landing_to_food"]:
    if c in d1.columns and pd.api.types.is_numeric_dtype(d1[c]):
        yA_name = c; break
if yA_name is None:
    numcols = [c for c in d1.columns if pd.api.types.is_numeric_dtype(d1[c])]
    yA_name = numcols[0] if numcols else None

A_summary = None
if yA_name is not None:
    y = d1[yA_name]
    X = d1.drop(columns=[yA_name], errors="ignore")
    # one-hot for season/habit if needed
    for cat in ["habit","season"]:
        if cat in X.columns and X[cat].dtype == object:
            X = pd.get_dummies(X, columns=[cat], drop_first=True)
    # numeric only
    X = X.select_dtypes(include=[np.number])
    # drop too-constant
    nun = X.nunique()
    X = X.loc[:, nun > 1]
    dfA = pd.concat([y, X], axis=1).dropna()
    if dfA.shape[0] >= 30 and dfA.shape[1] >= 2:
        yv = dfA.iloc[:,0].values
        Xv = dfA.iloc[:,1:]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(Xv)
        Xtr, Xte, ytr, yte = train_test_split(Xs, yv, test_size=0.3, random_state=42)
        lr = LinearRegression().fit(Xtr, ytr)
        ypred = lr.predict(Xte)
        mae = mean_absolute_error(yte, ypred)
        rmse = math.sqrt(mean_squared_error(yte, ypred))
        r2  = r2_score(yte, ypred)
        adj = adjusted_r2(r2, n=len(yte), p=Xte.shape[1])
        A_summary = (yA_name, len(ytr), len(yte), mae, rmse, r2, adj)
        coefA = pd.DataFrame({"variable": Xv.columns, "coef": lr.coef_}).sort_values("coef", ascending=False)
        coefA.to_csv("investigationA_coefficients.csv", index=False)
        # simple key scatter (top predictor vs y)
        top = coefA.iloc[0]["variable"] if not coefA.empty else None
        if top is not None:
            plt.figure()
            plt.scatter(dfA[top], dfA[yA_name])
            plt.xlabel(top); plt.ylabel(yA_name)
            plt.title(f"Investigation A: {top} vs {yA_name}")
            savefig(FIGDIR, "investigationA_top_scatter.png")

# Investigation B: Seasonal LR on dataset2 (Winter vs Spring) 
# Target: bat_landing_number (brief Table 2)
yB_name = None
for c in ["bat_landing_number","bat_landings","bat_landing_count"]:
    if c in d2.columns and pd.api.types.is_numeric_dtype(d2[c]):
        yB_name = c; break

B_summary = {}
if yB_name is not None:
    if "season" not in d2.columns:
        d2["season"] = d2["month_num"].apply(month_to_season)

    def fit_subset(df, tag):
        cand = [c for c in ["rat_arrival_number","rat_minutes","food_availability","hours_after_sunset","month_num"]
                if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not cand: return None
        use = [yB_name] + cand
        sub = df[use].dropna()
        if sub.shape[0] < 30: return None
        y = sub[yB_name].values
        X = sub[cand]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.3, random_state=42)
        lr = LinearRegression().fit(Xtr, ytr)
        ypred = lr.predict(Xte)
        mae = mean_absolute_error(yte, ypred)
        rmse = math.sqrt(mean_squared_error(yte, ypred))
        r2  = r2_score(yte, ypred)
        adj = adjusted_r2(r2, n=len(yte), p=Xte.shape[1])
        return {"subset": tag, "n_train": len(ytr), "n_test": len(yte),
                "MAE": mae, "RMSE": rmse, "R2": r2, "AdjR2": adj,
                "coef": pd.DataFrame({"variable": X.columns, "coef": lr.coef_})}

    resW = fit_subset(d2[d2["season"]=="Winter"], "Winter")
    resS = fit_subset(d2[d2["season"]=="Spring"], "Spring")
    B_summary["Winter"] = None if resW is None else {k: resW[k] for k in ["n_train","n_test","MAE","RMSE","R2","AdjR2"]}
    B_summary["Spring"] = None if resS is None else {k: resS[k] for k in ["n_train","n_test","MAE","RMSE","R2","AdjR2"]}

    if resW is not None and resS is not None:
        coefB = resW["coef"].merge(resS["coef"], on="variable", how="outer", suffixes=("_Winter","_Spring"))
        coefB.to_csv("investigationB_coeff_compare.csv", index=False)
        # simple scatter pairs to comply with “one figure” rule
        plt.figure(figsize=(8,4))
        for i, row in coefB.iterrows():
            plt.scatter(i, row.get("coef_Winter", np.nan))
            plt.scatter(i, row.get("coef_Spring", np.nan))
        plt.xticks(range(len(coefB)), coefB["variable"], rotation=45, ha="right")
        plt.title("Investigation B: Coefficient Comparison (Winter vs Spring)")
        savefig(FIGDIR, "investigationB_coeff_compare.png")

lines = []
lines.append("# HIT140 Assessment 3 – Auto Results\n")
lines.append(f"- Loaded files: `{os.path.basename(p1)}`, `{os.path.basename(p2)}`\n")

if ci_info:
    c, mu, n, lo, hi = ci_info
    lines.append("## Confidence Interval (Week 3)\n")
    lines.append(f"- 95% CI for `{c}` (dataset1): mean={mu:.4f}, n={n}, CI=({lo:.4f}, {hi:.4f})\n")

if ttest_info:
    c, n1, n2, t, p = ttest_info
    lines.append("## Hypothesis Test (Week 4)\n")
    lines.append(f"- Two-sample t-test on `{c}` between rats_present groups: t={t:.4f}, p={p:.4f} (n1={n1}, n2={n2})\n")

if A_summary:
    yname, ntr, nte, mae, rmse, r2, adj = A_summary
    lines.append("## Investigation A – Linear Regression (Week 8–9)\n")
    lines.append(f"- Response: `{yname}` | Train={ntr} | Test={nte}\n")
    lines.append(f"- MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}, Adjusted R²={adj:.4f}\n")
    lines.append("- Coefficients saved: `investigationA_coefficients.csv`\n")

if B_summary:
    lines.append("## Investigation B – Seasonal Linear Regressions (Winter vs Spring)\n")
    for k, v in B_summary.items():
        if v is None:
            lines.append(f"- {k}: not enough data\n")
        else:
            lines.append(f"- {k}: Train={v['n_train']}, Test={v['n_test']}, MAE={v['MAE']:.4f}, RMSE={v['RMSE']:.4f}, R²={v['R2']:.4f}, AdjR²={v['AdjR2']:.4f}\n")
    lines.append("- Coefficient comparison saved: `investigationB_coeff_compare.csv`\n")

with open("HIT140_Assessment3_Results.md","w",encoding="utf-8") as f:
    f.write("\n".join(lines))

import webbrowser

def _open_path(p: str):

    try:
        if hasattr(os, "startfile"):
            os.startfile(p)  # type: ignore[attr-defined]
            return
    except Exception:
        pass
    try:
        webbrowser.open("file:///" + os.path.abspath(p).replace("\\", "/"))
    except Exception:
        pass

results_md = "HIT140_Assessment3_Results.md"
eda1 = "eda_dataset1_summary.csv"
eda2 = "eda_dataset2_summary.csv"
coefA_path = "investigationA_coefficients.csv"
coefB_path = "investigationB_coeff_compare.csv"
figdir = "figures"

print("\n================= RUN COMPLETE =================")
for p in [results_md, eda1, eda2, coefA_path, coefB_path, figdir]:
    if p and os.path.exists(p):
        print(" -", os.path.abspath(p))



