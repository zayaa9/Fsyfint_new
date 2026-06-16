"""methods.py — Эрсдэлийн оноожуулалтын 4 аргын нэгдсэн харьцуулалт."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import prep

RANDOM_STATE = 42
PDO, BASE_ODDS, BASE_SCORE = 20, 50, 600
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

DROP_FE = ["fe_overdue_x_util", "fe_ever_overdue", "fe_dpd_recent_flag",
           "fe_salary_gap", "fe_open_arr_ratio"]


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1

def ks_stat(y, p):
    order = np.argsort(p)
    ys = np.asarray(y)[order]
    nb, ng = ys.sum(), len(ys) - ys.sum()
    if nb == 0 or ng == 0:
        return 0.0
    cb = np.cumsum(ys) / nb
    cg = np.cumsum(1 - ys) / ng
    return float(np.max(np.abs(cb - cg)))

def psi(expected, actual, bins=10):
    q = np.quantile(expected, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    e = np.histogram(expected, q)[0] / len(expected) + 1e-6
    a = np.histogram(actual, q)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

def prob_to_score(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return OFFSET - FACTOR * np.log(p / (1 - p))


def get_features(df_seg):
    feat = [c for c in df_seg.columns
            if c not in prep.BASE_EXCLUDE and c not in DROP_FE]
    cat = ["region"] if "region" in feat else []
    return feat, cat

def fit_cat_maps(X_tr, cat_cols):
    maps = {}
    for c in cat_cols:
        cats = pd.Index(X_tr[c].astype(str).unique())
        maps[c] = {v: i for i, v in enumerate(cats)}
    return maps

def encode_for_trees(X, cat_cols, cat_maps=None):
    X = X.copy()
    for c in cat_cols:
        if cat_maps is not None and c in cat_maps:
            X[c] = X[c].astype(str).map(cat_maps[c]).fillna(-1).astype(int)
        else:
            X[c] = X[c].astype("category").cat.codes
    return X

def usable_features(X_tr, feat, min_nonnull=0.05):
    keep = []
    for c in feat:
        col = X_tr[c]
        if col.dtype == "object":
            if col.nunique(dropna=True) > 1:
                keep.append(c)
        else:
            if col.notna().mean() >= min_nonnull and col.nunique(dropna=True) > 1:
                keep.append(c)
    return keep


# Арга 1: WoE Scorecard
def run_scorecard(X_tr, X_te, y_tr, y_te, feat, cat, top_iv=20):
    from optbinning import BinningProcess
    bp = BinningProcess(
        variable_names=feat,
        categorical_variables=cat,
        selection_criteria={"iv": {"min": 0.02, "max": 0.70,
                                   "strategy": "highest", "top": top_iv}})
    bp.fit(X_tr[feat], y_tr)
    Xw_tr = bp.transform(X_tr[feat], metric="woe")
    Xw_te = bp.transform(X_te[feat], metric="woe")
    sel = list(Xw_tr.columns)
    corr = Xw_tr[sel].corr().abs()
    drop = set()
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            if corr.iloc[i, j] > 0.85:
                drop.add(sel[j])
    sel = [c for c in sel if c not in drop]
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)
    lr.fit(Xw_tr[sel], y_tr)
    p_tr = lr.predict_proba(Xw_tr[sel])[:, 1]
    p_te = lr.predict_proba(Xw_te[sel])[:, 1]
    iv_all = bp.summary().sort_values("iv", ascending=False)
    iv_tbl = iv_all[iv_all["name"].isin(sel)][["name", "iv"]].reset_index(drop=True)
    iv_tbl["coef"] = iv_tbl["name"].map(dict(zip(sel, lr.coef_[0])))
    return {"p_tr": p_tr, "p_te": p_te, "n_feat": len(sel),
            "iv_table": iv_tbl, "model": lr, "binning": bp, "selected": sel}


# Арга 2: LightGBM
def run_lgbm(X_tr, X_te, y_tr, feat, cat):
    import lightgbm as lgb
    cmaps = fit_cat_maps(X_tr[feat], cat)
    Xtr = encode_for_trees(X_tr[feat], cat, cmaps)
    Xte = encode_for_trees(X_te[feat], cat, cmaps)
    min_child = max(30, len(Xtr) // 300)
    Xf, Xv, yf, yv = train_test_split(
        Xtr, y_tr, test_size=0.20, random_state=RANDOM_STATE, stratify=y_tr)
    gbm = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.03, num_leaves=15,
        min_child_samples=min_child, subsample=0.8, colsample_bytree=0.7,
        reg_lambda=5.0, reg_alpha=1.0, random_state=RANDOM_STATE,
        n_jobs=-1, verbose=-1)
    gbm.fit(Xf, yf, eval_set=[(Xv, yv)], eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    return {"p_tr": gbm.predict_proba(Xtr)[:, 1],
            "p_te": gbm.predict_proba(Xte)[:, 1], "model": gbm}


# Арга 3: XGBoost
def run_xgb(X_tr, X_te, y_tr, feat, cat, max_depth=3, n_estimators=400, learning_rate=0.03):
    import xgboost as xgb
    cmaps = fit_cat_maps(X_tr[feat], cat)
    Xtr = encode_for_trees(X_tr[feat], cat, cmaps)
    Xte = encode_for_trees(X_te[feat], cat, cmaps)
    params = dict(
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=1.0,
        min_child_weight=max(30, len(Xtr) // 300),
        random_state=RANDOM_STATE, n_jobs=-1, eval_metric="auc",
        base_score=float(np.mean(y_tr)))
    clf = xgb.XGBClassifier(**params)
    clf.fit(Xtr, y_tr)
    return {"p_tr": clf.predict_proba(Xtr)[:, 1], "p_te": clf.predict_proba(Xte)[:, 1],
            "model": clf, "Xtr": Xtr, "Xte": Xte}


# Арга 4: xBooster
def run_xbooster(X_tr, X_te, y_tr, feat, cat):
    from xbooster.xgb_constructor import XGBScorecardConstructor
    xr = run_xgb(X_tr, X_te, y_tr, feat, cat, max_depth=2, n_estimators=200, learning_rate=0.05)
    Xtr, Xte, model = xr["Xtr"], xr["Xte"], xr["model"]
    sc = XGBScorecardConstructor(model, Xtr, pd.Series(y_tr))
    sc.construct_scorecard()
    sc.create_points(pdo=PDO, target_points=BASE_SCORE, target_odds=BASE_ODDS, precision_points=2)
    score_tr = np.asarray(sc.predict_score(Xtr))
    score_te = np.asarray(sc.predict_score(Xte))
    return {"score_tr": score_tr, "score_te": score_te,
            "p_te": xr["p_te"], "p_tr": xr["p_tr"], "constructor": sc}


def run_all(df_seg, target, which=("SC", "LGB", "XGB", "XBST")):
    n_bad = int(df_seg[target].sum())
    if n_bad < 70:
        return None
    feat, cat = get_features(df_seg)
    y = df_seg[target].values
    X = df_seg[feat].reset_index(drop=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    feat = usable_features(X_tr, feat)
    cat = [c for c in cat if c in feat]
    out = {"n": len(df_seg), "n_bad": n_bad, "bad_rate": df_seg[target].mean(),
           "y_te": y_te, "y_tr": y_tr}
    if "SC" in which:
        try:
            r = run_scorecard(X_tr, X_te, y_tr, y_te, feat, cat)
            out["SC"] = {"Gini": gini(y_te, r["p_te"]), "KS": ks_stat(y_te, r["p_te"]),
                         "PSI": psi(r["p_tr"], r["p_te"]),
                         "overfit": roc_auc_score(y_tr, r["p_tr"]) - roc_auc_score(y_te, r["p_te"]),
                         "p_te": r["p_te"], "n_feat": r["n_feat"], "iv_table": r["iv_table"],
                         "score_te": prob_to_score(r["p_te"])}
        except Exception as e:
            out["SC"] = {"error": str(e)}
    if "LGB" in which:
        try:
            r = run_lgbm(X_tr, X_te, y_tr, feat, cat)
            out["LGB"] = {"Gini": gini(y_te, r["p_te"]), "KS": ks_stat(y_te, r["p_te"]),
                          "PSI": psi(r["p_tr"], r["p_te"]),
                          "overfit": roc_auc_score(y_tr, r["p_tr"]) - roc_auc_score(y_te, r["p_te"]),
                          "p_te": r["p_te"]}
        except Exception as e:
            out["LGB"] = {"error": str(e)}
    if "XGB" in which:
        try:
            xr = run_xgb(X_tr, X_te, y_tr, feat, cat, max_depth=3)
            out["XGB"] = {"Gini": gini(y_te, xr["p_te"]), "KS": ks_stat(y_te, xr["p_te"]),
                          "PSI": psi(xr["p_tr"], xr["p_te"]),
                          "overfit": roc_auc_score(y_tr, xr["p_tr"]) - roc_auc_score(y_te, xr["p_te"]),
                          "p_te": xr["p_te"]}
        except Exception as e:
            out["XGB"] = {"error": str(e)}
    if "XBST" in which:
        try:
            r = run_xbooster(X_tr, X_te, y_tr, feat, cat)
            out["XBST"] = {"Gini": gini(y_te, -r["score_te"]), "KS": ks_stat(y_te, -r["score_te"]),
                           "PSI": psi(r["score_tr"], r["score_te"]),
                           "overfit": roc_auc_score(y_tr, -r["score_tr"]) - roc_auc_score(y_te, -r["score_te"]),
                           "score_te": r["score_te"]}
        except Exception as e:
            out["XBST"] = {"error": str(e)}
    return out
