"""
prep.py — Дата ачаалал, бизнес-логик цэвэрлэгээ, feature engineering.
credit_scorecard_segments_v2.ipynb-ийн логикийг refactor хийж, ШИНЭ
feature-ууд нэмсэн хувилбар. Бусад скрипт энэ модулийг дуудаж ажиллана.
"""
import numpy as np
import pandas as pd

DATA_PATH = "/sessions/determined-practical-keller/mnt/uploads/ZMS_HUR_data202606081515_v3 - Copy-42c98c91.csv"

# Энэ дата хувилбарт зөвхөн 2 target бий (15+ байхгүй) — хэрэглэгчийн "2 янзын 30+"
TARGETS_ALL = ["30+", "before_first_close_30+"]

RANDOM_STATE = 42


def load_raw():
    df = pd.read_csv(DATA_PATH)
    return df


def business_clean(df_raw):
    """Бизнес логикт суурилсан NaN цэвэрлэгээ (дүрмийн хүснэгт)."""
    df = df_raw.copy()

    salary_known = lambda d: (
        d["salary_avg_3m"].notna() | d["salary_avg_6m"].notna() | d["salary_avg_24m"].notna()
    )

    fill_rules = [
        ("salary_last_amt", 0, salary_known),
        ("salary_min_6m", 0, salary_known),
        ("salary_max_6m", 0, salary_known),
        ("current_org_cont_months", 0, lambda d: d["salary_last_amt"].notna()),
        ("salary_cv_6m", -1, lambda d: d["salary_avg_6m"] == 0),
        ("salary_growth_3m_vs_6m", -1, lambda d: (d["salary_avg_6m"] == 0) | (d["salary_avg_3m"] == 0)),
        ("salary_growth_3m_vs_prev3m", -1, lambda d: (d["salary_avg_prev3m"] == 0) | (d["salary_avg_3m"] == 0)),
        ("ln_closed_total_amt", 0, lambda d: d["ln_clsd_ln_cnt"] == 0),
        ("ln_open_total_balance", 0, lambda d: d["ln_open_ln_cnt"] == 0),
        ("ln_max_loan_concentration", 0, lambda d: (d["ln_closed_total_amt"] == 0) | (d["ln_ln_cnt"] == 0)),
        ("ln_avg_loan_amt", 0, lambda d: d["ln_ln_cnt"] == 0),
        ("ln_min_adv_amt", 0, lambda d: d["ln_ln_cnt"] == 0),
        ("ln_max_term_days", 0, lambda d: d["ln_ln_cnt"] == 0),
        ("ln_short_term_loan_ratio", 0, lambda d: d["ln_ln_cnt"] == 0),
        ("ln_avg_term_days", 0, lambda d: d["ln_ln_cnt"] == 0),
        ("ln_early_payoff_ratio", 0, lambda d: (d["ln_ln_cnt"] == 0) | (d["ln_clsd_ln_cnt"] == 0)),
        ("ln_utilization_ratio", 0, lambda d: (d["ln_ln_cnt"] == 0) | (d["ln_open_total_balance"] == 0)),
        ("line_total_amt", 0, lambda d: d["line_cnt"] == 0),
        ("line_total_balance", 0, lambda d: d["line_cnt"] == 0),
        ("line_min_adv_amt", 0, lambda d: d["line_cnt"] == 0),
        ("line_max_adv_amt", 0, lambda d: d["line_cnt"] == 0),
        ("line_utilization_ratio", 0, lambda d: (d["line_cnt"] == 0) | (d["line_total_balance"] == 0)),
        ("line_early_payoff_ratio", 0, lambda d: (d["line_cnt"] == 0) | (d["line_closed_ln_cnt"] == 0)),
        ("avg_days_between_loans", 0, lambda d: d["adv_date_range_days"] == 0),
    ]

    for col, fill_value, condition in fill_rules:
        if col in df.columns:
            df.loc[df[col].isna() & condition(df), col] = fill_value
    return df


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


def feature_engineering(df):
    """Анхны fe_* фичерүүд + ШИНЭ эрсдэлийн фичерүүд."""
    df = df.copy()
    df["region"] = df["city_name"].astype(str).str.split("-").str[0]

    sal6 = df["salary_avg_6m"].replace(0, np.nan)
    sal3 = df["salary_avg_3m"].replace(0, np.nan)

    # ── Анхны фичерүүд (notebook-оос) ──────────────────────────────
    df["fe_dti_line"] = _safe_div(df["line_total_balance"], sal6)
    df["fe_dti_ln"] = _safe_div(df["ln_open_total_balance"], sal6)
    df["fe_dti_total"] = _safe_div(
        df["line_total_balance"].fillna(0) + df["ln_open_total_balance"].fillna(0), sal6)
    df["fe_payment_burden"] = _safe_div(df["zms_monthly_payment"], sal3)
    df["fe_bbsb_ratio"] = _safe_div(df["bbsb_lender_cnt"], df["total_lender_cnt"])
    df["fe_overdue_ratio"] = _safe_div(
        df["ln_overdue_ln_cnt"].fillna(0) + df["line_overdue_ln_cnt"].fillna(0),
        df["total_ln_cnt"])
    df["fe_loan_per_org"] = _safe_div(df["total_ln_cnt"], df["total_ln_org_cnt"])
    df["fe_maxconc_to_sal"] = _safe_div(df["line_max_adv_amt"], sal6)
    df["fe_avg_loan_to_sal"] = _safe_div(df["ln_avg_loan_amt"], sal6)

    # ── ШИНЭ ФИЧЕРҮҮД — зээлийн эрсдэлийн гол хөдөлгөгч хүчин зүйлс ──
    # Эрсдэлийн уран зохиолд: (1) сүүлийн үеийн төлбөрийн зан төлөв,
    # (2) өрийн дарамт, (3) утилизаци, (4) лендер концентраци,
    # (5) орлогын тогтворгүй байдал хамгийн хүчтэй нөлөөтэй.

    # 1) Delinquency дамжуулсан зан төлөв (хамгийн хүчтэй сигнал)
    df["fe_open_arr_ratio"] = _safe_div(df["open_arr_cnt"], df["total_ln_cnt"])  # идэвхтэй хугацаа хэтрэлт / нийт
    df["fe_overdue_x_util"] = df["fe_overdue_ratio"].fillna(0) * df["ln_utilization_ratio"].fillna(0)  # хэтрэлт+ачаалал interaction
    df["fe_dpd_recent_flag"] = df["has_dpd_12m"].fillna(0)  # сүүлийн 12 сар DPD
    df["fe_ever_overdue"] = df["ever_overdue_ratio"].fillna(0)

    # 2) Нийт өрийн дарамт ба утилизаци хосолсон
    df["fe_total_util"] = _safe_div(
        df["ln_open_total_balance"].fillna(0) + df["line_total_balance"].fillna(0),
        (df["ln_open_total_balance"].fillna(0) + df["line_total_balance"].fillna(0)
         + df["ln_closed_total_amt"].fillna(0) + 1))
    df["fe_balance_to_sal"] = _safe_div(
        df["ln_open_total_balance"].fillna(0) + df["line_total_balance"].fillna(0), sal6)

    # 3) Лендер / байгууллагын концентраци (олон лендер = эрсдэл)
    df["fe_bank_share"] = _safe_div(df["bank_lender_cnt"], df["total_lender_cnt"])
    df["fe_lenders_per_loan"] = _safe_div(df["total_lender_cnt"], df["total_ln_cnt"])

    # 4) Орлогын тогтворгүй байдал ба тасралт
    df["fe_salary_instability"] = df["salary_cv_6m"].where(df["salary_cv_6m"] >= 0, np.nan)
    df["fe_salary_gap"] = df["salary_gap_months"].fillna(0)
    df["fe_org_churn"] = df["org_change_cnt_24m"].fillna(0)  # ажил байнга солих = эрсдэл

    # 5) Зээлийн харилцааны recency ба эргэлт
    df["fe_recency"] = df["days_since_last_loan"]  # сүүлийн зээлээс хойшхи хугацаа
    df["fe_loan_velocity"] = _safe_div(df["total_ln_cnt"], df["adv_date_range_days"] / 365.0)  # жилд авсан зээл
    df["fe_short_term_reliance"] = df["ln_short_term_loan_ratio"].fillna(0)

    # 6) Зээлийн портфелийн чанар
    df["fe_normal_ratio"] = _safe_div(
        df["ln_normal_ln_cnt"].fillna(0) + df["line_normal_ln_cnt"].fillna(0),
        df["total_ln_cnt"])
    df["fe_closed_ratio"] = _safe_div(df["ln_clsd_ln_cnt"], df["ln_ln_cnt"])  # хаасан/нийт = туршлага
    df["fe_collateral_burden"] = _safe_div(
        df["duty_ls_cnt"].fillna(0) + df["avlaga_cnt"].fillna(0), df["total_ln_cnt"])

    return df


def make_clean_df():
    """Бүх алхмыг нэгтгэж, цэвэр DataFrame буцаана."""
    df_raw = load_raw()
    df = business_clean(df_raw)
    df = feature_engineering(df)
    return df


# Сегментийн тодорхойлолтыг index-ээс хамааралгүйгээр буцаах
def segment_masks(df):
    hur = df["hashur"].fillna(0).astype(int)
    zms = df["haszms"].fillna(0).astype(int)
    return {
        "HUR+ZMS": (hur == 1) & (zms == 1),
        "HUR_only": (hur == 1) & (zms == 0),
        "ZMS_only": (hur == 0) & (zms == 1),
        "Neither": (hur == 0) & (zms == 0),
        "All": pd.Series(True, index=df.index),
    }


# Feature-ээс үргэлж хасах баганууд (ID, огноо, target, сегмент тодорхойлогч)
BASE_EXCLUDE = [
    "cust_code", "scr_id", "city_name",
    "current_org_name", "first_loan_date", "last_loan_date",
    "hashur", "haszms",
] + TARGETS_ALL


if __name__ == "__main__":
    df = make_clean_df()
    print("Clean df:", df.shape)
    fe = [c for c in df.columns if c.startswith("fe_")]
    print(f"FE features ({len(fe)}):", fe)
    for t in TARGETS_ALL:
        print(f"  {t}: bad_rate={df[t].mean():.4f}")
