#!/usr/bin/env python3
"""ChurnShield ML pipeline.

Generates a synthetic telecom customer panel modelled on the IBM Telco Churn schema
(usage history, billing, interactions, churn indicator) and trains:

  1. Churn model      -> Gradient Boosting classifier, evaluated with PR-AUC (5-fold CV + holdout)
  2. Uplift model     -> X-Learner (Kuenzeel et al. 2019) and a two-model T-Learner baseline,
                         evaluated with Qini / AUUC on a randomised holdout
  3. Customer scoring -> churn probability, uplift, segment (persuadable / sure thing /
                         lost cause / sleeping dog), CLV in INR

Artifacts are written to server/data/ for the API + dashboard.

Run: python3 ml/build_artifacts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "ml" / "data"
OUT_DIR = ROOT / "server" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "tenure", "monthly_charges_inr", "total_charges_inr", "gb_used", "voice_minutes",
    "sms_count", "support_tickets", "complaints", "nps", "last_contact_days",
    "app_logins", "late_payments", "bill_shock_pct", "senior_citizen",
]
CATEGORICAL = [
    "gender", "partner", "dependents", "contract", "internet_service", "phone_service",
    "multiple_lines", "online_security", "tech_support", "streaming_tv",
    "streaming_movies", "paperless_billing", "payment_method",
]
FEATURES = NUMERIC + CATEGORICAL

MARGIN = 0.65  # gross margin on subscription revenue
HORIZON_MONTHS = 12  # decisioning horizon for retained value


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. Synthetic dataset generation (IBM Telco structure + usage/interactions)
# ---------------------------------------------------------------------------
def generate_dataset(n: int = 7043, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Tenure mix: new / mid / loyal
    seg = rng.choice([0, 1, 2], size=n, p=[0.30, 0.35, 0.35])
    tenure = np.where(seg == 0, rng.integers(0, 12, n), np.where(seg == 1, rng.integers(12, 37, n), rng.integers(37, 73, n)))

    contract = np.empty(n, dtype=object)
    p_contract = {0: [0.82, 0.13, 0.05], 1: [0.55, 0.25, 0.20], 2: [0.30, 0.28, 0.42]}
    for i in range(n):
        contract[i] = rng.choice(["Month-to-month", "One year", "Two year"], p=p_contract[seg[i]])

    gender = rng.choice(["Female", "Male"], size=n)
    senior = (rng.random(n) < 0.16).astype(int)
    partner = np.where(rng.random(n) < 0.48, "Yes", "No")
    dependents = np.where(rng.random(n) < 0.30, "Yes", "No")
    phone_service = np.where(rng.random(n) < 0.90, "Yes", "No")
    multiple_lines = np.where(phone_service == "No", "No phone service", np.where(rng.random(n) < 0.42, "Yes", "No"))
    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.36, 0.42, 0.22])

    def addon(p_yes):
        return np.where(internet == "No", "No internet service", np.where(rng.random(n) < p_yes, "Yes", "No"))

    online_security = addon(0.36)
    online_backup = addon(0.44)
    device_protection = addon(0.44)
    tech_support = addon(0.36)
    streaming_tv = addon(0.48)
    streaming_movies = addon(0.50)

    paperless = np.where(rng.random(n) < 0.59, "Yes", "No")
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n, p=[0.34, 0.20, 0.22, 0.24],
    )

    # Billing in INR
    monthly = np.full(n, 249.0)  # voice base plan
    monthly += np.where(internet == "DSL", 349.0, np.where(internet == "Fiber optic", 699.0, 0.0))
    monthly += np.where(multiple_lines == "Yes", 99.0, 0.0)
    monthly += np.where(online_security == "Yes", 99.0, 0.0)
    monthly += np.where(online_backup == "Yes", 79.0, 0.0)
    monthly += np.where(device_protection == "Yes", 79.0, 0.0)
    monthly += np.where(tech_support == "Yes", 129.0, 0.0)
    monthly += np.where(streaming_tv == "Yes", 149.0, 0.0)
    monthly += np.where(streaming_movies == "Yes", 149.0, 0.0)
    monthly += rng.normal(0, 45, n)
    monthly = np.round(np.clip(monthly, 199, 1650), 0)
    total = np.round(monthly * np.maximum(tenure, 1) * rng.uniform(0.92, 1.06, n), 0)

    # Usage history
    gb_used = np.where(
        internet == "Fiber optic", rng.gamma(2.0, 28.0, n),
        np.where(internet == "DSL", rng.gamma(2.0, 11.0, n), 0.0),
    )
    gb_used = np.round(gb_used, 1)
    voice_minutes = np.round(np.clip(rng.normal(330, 120, n) * (phone_service == "Yes"), 0, None), 0)
    sms_count = np.where(phone_service == "Yes", rng.poisson(32, n), 0)

    # Interaction history
    support_tickets = np.clip(rng.poisson(0.7 + 1.2 * (internet == "Fiber optic"), n), 0, 9)
    complaints = np.clip(rng.poisson(0.55), 0, 5)
    nps = np.clip(np.round(rng.normal(6.6 - 0.18 * support_tickets - 0.55 * complaints, 2.1)), 0, 10).astype(int)
    last_contact_days = rng.integers(1, 181, n)
    app_logins = np.clip(rng.poisson(np.maximum(2.0, 20.0 - 0.18 * tenure - 1.5 * complaints)), 0, 90)
    late_payments = np.clip(rng.poisson(0.42), 0, 5)
    bill_shock_pct = np.where(rng.random(n) < 0.65, 0.0, rng.uniform(3.0, 22.0, n)).round(1)

    # ---- Churn data-generating process (logit) ---------------------------
    c = np.where(contract == "Month-to-month", 1.05, np.where(contract == "One year", 0.0, -1.25))
    churn_logit = (
        -1.10
        + c
        - 0.035 * np.minimum(tenure, 48)
        + 0.45 * (internet == "Fiber optic")
        + 0.18 * support_tickets
        + 0.35 * complaints
        + 0.28 * np.minimum(late_payments, 3)
        + 0.035 * np.minimum(bill_shock_pct, 20)
        - 0.11 * (nps - 6)
        + 0.32 * (payment_method == "Electronic check")
        + 0.22 * senior
        - 0.28 * (dependents == "Yes")
        - 0.15 * (partner == "Yes")
        + 0.0004 * (monthly - 600)
        - 0.35 * (tech_support == "Yes")
        - 0.30 * (online_security == "Yes")
        - 0.0016 * gb_used
        - 0.012 * app_logins
        + rng.normal(0, 0.55, n)
    )
    p_base = np.clip(sigmoid(churn_logit), 0.01, 0.97)

    # ---- Uplift data-generating process (offer-induced churn reduction) --
    tau_logit = (
        -0.70
        + 0.80 * (bill_shock_pct >= 8)
        + 0.45 * (bill_shock_pct >= 15)
        + 0.60 * (contract == "Month-to-month")
        - 0.15 * (contract == "Two year")
        + 0.50 * ((tenure >= 3) & (tenure <= 30))
        - 0.70 * (complaints >= 2)
        - 0.50 * (tenure >= 48)
        + 0.40 * (nps <= 5)
        - 0.35 * (support_tickets >= 4)
        + 0.45 * (late_payments >= 1)
        + 0.30 * (internet == "Fiber optic")
        + rng.normal(0, 0.60, n)
    )
    tau = 0.50 * sigmoid(tau_logit) - 0.11  # can be negative -> sleeping dogs
    p_treated_churn = np.clip(p_base - tau, 0.01, 0.99)

    # ---- Historical randomised retention campaign ------------------------
    prop_logit = -0.35 + 0.35 * (contract == "Month-to-month") + 0.5 * (p_base - 0.3) + 0.25 * (tenure < 24)
    propensity = np.clip(sigmoid(prop_logit), 0.15, 0.8)
    treated = (rng.random(n) < propensity).astype(int)

    churn_risk = np.where(treated == 1, p_treated_churn, p_base)
    churned = (rng.random(n) < churn_risk).astype(int)
    retained = 1 - churned

    df = pd.DataFrame({
        "customer_id": [f"CS{10000 + i}" for i in range(n)],
        "gender": gender, "senior_citizen": senior, "partner": partner, "dependents": dependents,
        "tenure": tenure, "phone_service": phone_service, "multiple_lines": multiple_lines,
        "internet_service": internet, "online_security": online_security, "online_backup": online_backup,
        "device_protection": device_protection, "tech_support": tech_support,
        "streaming_tv": streaming_tv, "streaming_movies": streaming_movies,
        "contract": contract, "paperless_billing": paperless, "payment_method": payment_method,
        "monthly_charges_inr": monthly, "total_charges_inr": total,
        "gb_used": gb_used, "voice_minutes": voice_minutes, "sms_count": sms_count,
        "support_tickets": support_tickets, "complaints": complaints, "nps": nps,
        "last_contact_days": last_contact_days, "app_logins": app_logins,
        "late_payments": late_payments, "bill_shock_pct": bill_shock_pct,
        "historical_treated": treated, "retained": retained, "churned": churned,
        "_p_base": p_base, "_tau": tau,
    })
    return df


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def gbm_classifier(**kw) -> Pipeline:
    params = dict(n_estimators=240, learning_rate=0.05, max_depth=3, subsample=0.85, min_samples_leaf=12, random_state=SEED)
    params.update(kw)
    return Pipeline([("pre", make_preprocessor()), ("model", GradientBoostingClassifier(**params))])


def gbm_regressor(**kw) -> Pipeline:
    params = dict(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.85, min_samples_leaf=20, random_state=SEED)
    params.update(kw)
    return Pipeline([("pre", make_preprocessor()), ("model", GradientBoostingRegressor(**params))])


def fit_x_learner(X: pd.DataFrame, y: np.ndarray, t: np.ndarray):
    """X-Learner (Kunzel et al., 2019) with GBM base learners."""
    propensity = Pipeline([("pre", make_preprocessor()), ("model", LogisticRegression(max_iter=2000))])
    propensity.fit(X, t)
    mu0 = gbm_classifier().fit(X[t == 0], y[t == 0])
    mu1 = gbm_classifier().fit(X[t == 1], y[t == 1])
    d1 = y[t == 1] - mu0.predict_proba(X[t == 1])[:, 1]
    d0 = mu1.predict_proba(X[t == 0])[:, 1] - y[t == 0]
    tau1 = gbm_regressor(min_samples_leaf=25).fit(X[t == 1], d1)
    tau0 = gbm_regressor(min_samples_leaf=25).fit(X[t == 0], d0)

    def predict(Xq: pd.DataFrame) -> np.ndarray:
        e = propensity.predict_proba(Xq)[:, 1]
        return np.clip(e * tau0.predict(Xq) + (1 - e) * tau1.predict(Xq), -1.0, 1.0)

    return predict, (propensity, mu0, mu1, tau0, tau1)


def fit_two_model(X: pd.DataFrame, y: np.ndarray, t: np.ndarray):
    """Two-model (T-learner): separate outcome models for treated and control."""
    mu0 = gbm_classifier().fit(X[t == 0], y[t == 0])
    mu1 = gbm_classifier().fit(X[t == 1], y[t == 1])
    return lambda Xq: np.clip(mu1.predict_proba(Xq)[:, 1] - mu0.predict_proba(Xq)[:, 1], -1.0, 1.0)


def qini_curve(uplift: np.ndarray, y: np.ndarray, t: np.ndarray):
    order = np.argsort(-uplift, kind="mergesort")
    ys, ts = y[order].astype(float), t[order].astype(float)
    nt = np.cumsum(ts)
    nc = np.cumsum(1 - ts)
    yt = np.cumsum(ys * ts)
    yc = np.cumsum(ys * (1 - ts))
    q = yt - np.where(nc > 0, yc * nt / np.maximum(nc, 1.0), 0.0)
    return q


def uplift_metrics(uplift: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    """Qini / AUUC with a random-targeting baseline.

    `qini_per_1000`: extra retained customers per 1,000 customers targeted with the
    model vs random targeting (mean qini area minus the linear random baseline).
    """
    n = len(y)
    q = qini_curve(uplift, y, t)
    random_area = 0.5 * q[-1]
    auuc_mean = float(q.mean())
    qini_coef = (auuc_mean - random_area / n * n) if False else (float(q.mean()) - float(random_area))
    # per-customer units then scale to per 1000 targeted
    qini_per_1000 = qini_coef / n * 1000.0
    auuc_per_1000 = auuc_mean / n * 1000.0
    idx = np.linspace(0, n - 1, 25).astype(int)
    curve = [
        {"fraction": round((k + 1) / n, 4), "qini": round(float(q[k]), 1),
         "random": round(float(q[-1] * (k + 1) / n), 1)}
        for k in idx
    ]
    return {
        "auuc_per_1000": round(auuc_per_1000, 2),
        "qini_coefficient_per_1000": round(qini_per_1000, 2),
        "qini_total": round(float(q[-1]), 1),
        "qini_curve": curve,
    }


def feature_importance(model: Pipeline, top: int = 14):
    names = model.named_steps["pre"].get_feature_names_out()
    imp = model.named_steps["model"].feature_importances_
    pairs = sorted(zip(names, imp), key=lambda p: -p[1])[:top]
    clean = []
    for name, val in pairs:
        n = name.replace("num__", "").replace("cat__", "").replace("_", " ")
        clean.append({"feature": n, "importance": round(float(val), 4)})
    return clean


def segment_of(uplift: float, churn_prob: float) -> str:
    if uplift < -0.015:
        return "sleeping_dog"
    if uplift >= 0.045:
        return "persuadable"
    if churn_prob >= 0.35:
        return "lost_cause"
    return "sure_thing"


def risk_band(churn_prob: float) -> str:
    if churn_prob < 0.15:
        return "low"
    if churn_prob < 0.35:
        return "medium"
    if churn_prob < 0.60:
        return "high"
    return "critical"


DEFAULT_OFFERS = [
    {"id": "ofr_discount_10", "name": "Loyalty Discount 10%", "type": "discount", "discount_pct": 10,
     "duration_months": 6, "fixed_cost_inr": 150, "effectiveness": 0.95,
     "description": "10% off the monthly bill for 6 months; low-cost save for price-sensitive customers."},
    {"id": "ofr_discount_20", "name": "Win-Back Discount 20%", "type": "discount", "discount_pct": 20,
     "duration_months": 6, "fixed_cost_inr": 250, "effectiveness": 1.15,
     "description": "20% off for 6 months for customers with a recent bill shock."},
    {"id": "ofr_data_boost", "name": "Free Data Boost", "type": "upgrade", "discount_pct": 0,
     "duration_months": 6, "fixed_cost_inr": 420, "effectiveness": 1.10,
     "description": "Adds 15 GB/month of extra data at no charge for 6 months."},
    {"id": "ofr_contract_upgrade", "name": "Contract Upgrade + 15% Off", "type": "upgrade", "discount_pct": 15,
     "duration_months": 12, "fixed_cost_inr": 900, "effectiveness": 1.30,
     "description": "Move month-to-month customers to a one-year plan with 15% off for 12 months."},
    {"id": "ofr_priority_support", "name": "Priority Care Bundle", "type": "bundle", "discount_pct": 5,
     "duration_months": 3, "fixed_cost_inr": 320, "effectiveness": 1.05,
     "description": "5% off plus dedicated priority support queue for 3 months."},
    {"id": "ofr_device_credit", "name": "Device Upgrade Credit", "type": "upgrade", "discount_pct": 0,
     "duration_months": 12, "fixed_cost_inr": 1400, "effectiveness": 1.25,
     "description": "One-time INR 1,400 device upgrade credit on a 12-month renewal."},
]


def main() -> None:
    print("[1/5] Generating synthetic telecom dataset (IBM Telco schema, INR billing)...")
    df = generate_dataset()
    raw_csv = DATA_DIR / "telco_churn.csv"
    df.drop(columns=["_p_base", "_tau"]).to_csv(raw_csv, index=False)
    print(f"      rows={len(df)} churn_rate={df['churned'].mean():.3f} treated={df['historical_treated'].mean():.3f} -> {raw_csv}")

    X = df[FEATURES]
    y_churn = df["churned"].to_numpy()
    y_retain = df["retained"].to_numpy()
    t = df["historical_treated"].to_numpy()

    # ---------------- Churn model: 5-fold CV PR-AUC ------------------------
    print("[2/5] Training churn model (Gradient Boosting) with 5-fold PR-AUC...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_pr_auc, cv_roc_auc = [], []
    oof = np.zeros(len(df))
    for tr, va in skf.split(X, y_churn):
        m = gbm_classifier().fit(X.iloc[tr], y_churn[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        cv_pr_auc.append(average_precision_score(y_churn[va], p))
        cv_roc_auc.append(roc_auc_score(y_churn[va], p))

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_churn, test_size=0.25, stratify=y_churn, random_state=SEED)
    hold_model = gbm_classifier().fit(X_tr, y_tr)
    p_te = hold_model.predict_proba(X_te)[:, 1]
    pr_auc = average_precision_score(y_te, p_te)
    roc_auc = roc_auc_score(y_te, p_te)
    prec, rec, thr = precision_recall_curve(y_te, p_te)
    pr_curve_idx = np.linspace(0, len(rec) - 1, 40).astype(int)
    pr_curve = [
        {"recall": round(float(rec[i]), 3), "precision": round(float(prec[i]), 3),
         "threshold": round(float(thr[min(i, len(thr) - 1)]), 3)}
        for i in pr_curve_idx
    ]
    # operating point at threshold 0.5
    pred05 = p_te >= 0.5
    op_precision = float((y_te[pred05].sum() / max(pred05.sum(), 1)))
    op_recall = float(pred05.sum() / max(y_te.sum(), 1))
    op_f1 = 2 * op_precision * op_recall / max(op_precision + op_recall, 1e-9)

    churn_metrics = {
        "model": "GradientBoostingClassifier (depth 3, 240 trees, learning rate 0.05)",
        "target": "churned (1 = customer left)",
        "baseline_positive_rate": round(float(y_churn.mean()), 4),
        "cv_pr_auc_mean": round(float(np.mean(cv_pr_auc)), 4),
        "cv_pr_auc_std": round(float(np.std(cv_pr_auc)), 4),
        "cv_pr_auc_folds": [round(float(v), 4) for v in cv_pr_auc],
        "cv_roc_auc_mean": round(float(np.mean(cv_roc_auc)), 4),
        "holdout_pr_auc": round(float(pr_auc), 4),
        "holdout_roc_auc": round(float(roc_auc), 4),
        "pr_auc_lift_vs_base": round(float(pr_auc / max(y_churn.mean(), 1e-9)), 2),
        "threshold_0_5": {
            "precision": round(op_precision, 3), "recall": round(op_recall, 3), "f1": round(op_f1, 3),
        },
        "pr_curve": pr_curve,
        "feature_importance": None,  # filled below
        "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
    }

    # ---------------- Uplift models on a randomised split ------------------
    print("[3/5] Training uplift models (X-Learner + Two-Model T-Learner)...")
    idx_all = np.arange(len(df))
    strat = t * 2 + y_retain
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.3, stratify=strat, random_state=SEED)
    X_u_tr, X_u_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_u_tr, y_u_te = y_retain[tr_idx], y_retain[te_idx]
    t_u_tr, t_u_te = t[tr_idx], t[te_idx]

    x_predict, _ = fit_x_learner(X_u_tr, y_u_tr, t_u_tr)
    mm_predict = fit_two_model(X_u_tr, y_u_tr, t_u_tr)
    uplift_x_te = x_predict(X_u_te)
    uplift_mm_te = mm_predict(X_u_te)

    metrics_x = uplift_metrics(uplift_x_te, y_u_te, t_u_te)
    metrics_mm = uplift_metrics(uplift_mm_te, y_u_te, t_u_te)
    # decile table for X-learner: observed retention lift by predicted uplift decile
    order = np.argsort(-uplift_x_te)
    decile_rows = 10
    chunk = len(order) // decile_rows
    deciles = []
    for d in range(decile_rows):
        sel = order[d * chunk:(d + 1) * chunk] if d < decile_rows - 1 else order[d * chunk:]
        tr_mask = t_u_te[sel] == 1
        ct_mask = ~tr_mask
        rate_t = float(y_u_te[sel][tr_mask].mean()) if tr_mask.sum() else None
        rate_c = float(y_u_te[sel][ct_mask].mean()) if ct_mask.sum() else None
        deciles.append({
            "decile": d + 1,
            "predicted_uplift": round(float(uplift_x_te[sel].mean()), 4),
            "treated_retention": round(rate_t, 4) if rate_t is not None else None,
            "control_retention": round(rate_c, 4) if rate_c is not None else None,
            "observed_lift": round((rate_t - rate_c), 4) if (rate_t is not None and rate_c is not None) else None,
            "n": int(len(sel)),
        })

    uplift_metrics_doc = {
        "treatment": "historical_treated (randomised retention offer exposure)",
        "outcome": "retained (1 = customer stayed)",
        "x_learner": {"model": "X-Learner (propensity LR + 4 GBM learners)", **metrics_x},
        "two_model": {"model": "Two-Model T-Learner (separate GBM per arm)", **metrics_mm},
        "selected_model": "x_learner",
        "holdout_rows": int(len(te_idx)),
        "decile_lift": deciles,
    }

    # ---------------- Retrain on full data & score every customer ----------
    print("[4/5] Refitting on full panel and scoring customers...")
    churn_model = gbm_classifier().fit(X, y_churn)
    churn_prob = churn_model.predict_proba(X)[:, 1]
    x_full_predict, _ = fit_x_learner(X, y_retain, t)
    uplift = x_full_predict(X)
    churn_metrics["feature_importance"] = feature_importance(churn_model)

    df["churn_prob"] = churn_prob
    df["uplift"] = uplift
    df["risk_band"] = [risk_band(p) for p in churn_prob]
    df["segment"] = [segment_of(u, p) for u, p in zip(uplift, churn_prob)]
    df["clv_inr"] = (df["monthly_charges_inr"] * HORIZON_MONTHS * MARGIN).round(0)

    customer_cols = [
        "customer_id", "gender", "senior_citizen", "partner", "dependents", "tenure", "contract",
        "internet_service", "phone_service", "multiple_lines", "online_security", "online_backup",
        "device_protection", "tech_support", "streaming_tv", "streaming_movies",
        "paperless_billing", "payment_method", "monthly_charges_inr", "total_charges_inr",
        "gb_used", "voice_minutes", "sms_count", "support_tickets", "complaints", "nps",
        "last_contact_days", "app_logins", "late_payments", "bill_shock_pct",
        "churn_prob", "uplift", "risk_band", "segment", "clv_inr",
        "historical_treated", "churned",
    ]
    out = df[customer_cols].copy()
    out["churn_prob"] = out["churn_prob"].round(4)
    out["uplift"] = out["uplift"].round(4)
    customers = out.to_dict(orient="records")
    (OUT_DIR / "customers.json").write_text(json.dumps(customers, separators=(",", ":")))

    seg_counts = out["segment"].value_counts().to_dict()
    band_counts = out["risk_band"].value_counts().to_dict()
    dataset_summary = {
        "rows": int(len(df)),
        "columns": int(len(customer_cols)),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "historical_treatment_rate": round(float(df["historical_treated"].mean()), 4),
        "avg_tenure_months": round(float(df["tenure"].mean()), 1),
        "avg_monthly_charges_inr": round(float(df["monthly_charges_inr"].mean()), 0),
        "avg_monthly_charges": round(float(df["monthly_charges_inr"].mean()), 0),
        "total_monthly_revenue_inr": round(float(df["monthly_charges_inr"].sum()), 0),
        "currency": "INR",
        "tenure_range": [int(df["tenure"].min()), int(df["tenure"].max())],
        "contract_counts": {k: int(v) for k, v in out["contract"].value_counts().items()},
        "segments": {
            "persuadable": int(seg_counts.get("persuadable", 0)),
            "sure_thing": int(seg_counts.get("sure_thing", 0)),
            "lost_cause": int(seg_counts.get("lost_cause", 0)),
            "sleeping_dog": int(seg_counts.get("sleeping_dog", 0)),
        },
        "risk_bands": {
            "low": int(band_counts.get("low", 0)),
            "medium": int(band_counts.get("medium", 0)),
            "high": int(band_counts.get("high", 0)),
            "critical": int(band_counts.get("critical", 0)),
        },
        "segment_definitions": {
            "persuadable": "uplift >= 0.045: retention offer measurably reduces churn",
            "sure_thing": "low risk, uplift < 0.045: would stay without an offer",
            "lost_cause": "churn_prob >= 0.35 and no meaningful uplift",
            "sleeping_dog": "uplift < -0.015: offer may backfire",
        },
        "unit_economics": {
            "currency": "INR", "horizon_months": HORIZON_MONTHS, "gross_margin": MARGIN,
            "clv_formula": "monthly_charges_inr * 12 * 0.65",
            "uplift_formula": "P(retained | treated) - P(retained | control) via X-Learner",
        },
        "data_sources": {
            "raw_csv": "ml/data/telco_churn.csv",
            "generator": "ml/build_artifacts.py (synthetic panel on the IBM Telco Churn schema)",
        },
    }

    metrics_doc = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "currency": "INR",
        "dataset": dataset_summary,
        "churn": churn_metrics,
        "uplift": uplift_metrics_doc,
        "cv_oof_pr_auc": round(float(average_precision_score(y_churn, oof)), 4),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics_doc, indent=2))
    (OUT_DIR / "offers.json").write_text(json.dumps({"offers": DEFAULT_OFFERS}, indent=2))

    print("[5/5] Done.")
    print(f"      Churn  PR-AUC CV={np.mean(cv_pr_auc):.3f}  holdout={pr_auc:.3f}  ROC-AUC={roc_auc:.3f}")
    print(f"      Uplift X-Learner qini/1000={metrics_x['qini_coefficient_per_1000']}  "
          f"Two-Model qini/1000={metrics_mm['qini_coefficient_per_1000']}")
    print(f"      Segments: {dataset_summary['segments']}")
    print(f"      Wrote {OUT_DIR}/customers.json ({len(customers)} rows), metrics.json, offers.json")


if __name__ == "__main__":
    main()
