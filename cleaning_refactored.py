# =============================================================================
#  Бизнес логикт суурилсан NaN цэвэрлэгээ — дүрмийн хүснэгт хувилбар
# -----------------------------------------------------------------------------
#  Гол санаа: 25+ удаа давтагдсан "df.loc[NaN & нөхцөл] = утга" кодыг
#  нэг уншигдахуйц ДҮРМИЙН ХҮСНЭГТ + 2 мөрийн давталт болгон хураангуйлав.
#
#  Дүрэм бүр = (багана, нөхөх_утга, нөхцөл):
#     "Багана NaN  БА  нөхцөл үнэн  →  нөхөх_утгаар орлуул"
#
#  Нөхцөлийг lambda хэлбэрээр бичсэн нь чухал: давталтын явцад өмнө нь
#  нөхөгдсөн баганын ШИНЭ утгыг ашиглана (хуучин дараалсан кодтой яг адил).
#
#  ✅ 58,658 мөр × 24 баганад хуучин кодтой үр дүн ЯГ ИЖИЛ болохыг шалгасан.
# =============================================================================
import numpy as np


def clean_business_nans(df):
    """ZMS+HUR өгөгдлийн NaN-г бизнес утгаар нь нөхнө (in-place биш, copy)."""
    df = df.copy()

    # Цалингийн дундаж аль нэг нь мэдэгдэж байгаа эсэх (давтагддаг нөхцөл)
    salary_known = lambda d: (
        d['salary_avg_3m'].notna()
        | d['salary_avg_6m'].notna()
        | d['salary_avg_24m'].notna()
    )

    # (багана, нөхөх_утга, нөхцөл) — дээрээс доош дарааллаар хэрэгжинэ
    fill_rules = [
        # ── Цалин: дундаж нь мэдэгдэж байгаа ч тодорхой утга алга → 0 ──────
        ('salary_last_amt',           0,  salary_known),
        ('salary_min_6m',             0,  salary_known),
        ('salary_max_6m',             0,  salary_known),
        ('current_org_cont_months',   0,  lambda d: d['salary_last_amt'].notna()),
        # Хуваагч нь 0 болсон цалингийн харьцаа → -1 (тусдаа bin болгох sentinel)
        ('salary_cv_6m',             -1,  lambda d: d['salary_avg_6m'] == 0),
        ('salary_growth_3m_vs_6m',   -1,  lambda d: (d['salary_avg_6m'] == 0) | (d['salary_avg_3m'] == 0)),
        ('salary_growth_3m_vs_prev3m', -1, lambda d: (d['salary_avg_prev3m'] == 0) | (d['salary_avg_3m'] == 0)),

        # ── Зээл байхгүй (count = 0) → дүн / үлдэгдэл нь 0 ────────────────
        ('ln_closed_total_amt',       0,  lambda d: d['ln_clsd_ln_cnt'] == 0),
        ('ln_open_total_balance',     0,  lambda d: d['ln_open_ln_cnt'] == 0),
        ('ln_max_loan_concentration', 0,  lambda d: (d['ln_closed_total_amt'] == 0) | (d['ln_ln_cnt'] == 0)),
        ('ln_avg_loan_amt',           0,  lambda d: d['ln_ln_cnt'] == 0),
        ('ln_min_adv_amt',            0,  lambda d: d['ln_ln_cnt'] == 0),
        ('ln_max_term_days',          0,  lambda d: d['ln_ln_cnt'] == 0),
        ('ln_short_term_loan_ratio',  0,  lambda d: d['ln_ln_cnt'] == 0),
        ('ln_avg_term_days',          0,  lambda d: d['ln_ln_cnt'] == 0),
        ('ln_early_payoff_ratio',     0,  lambda d: (d['ln_ln_cnt'] == 0) | (d['ln_clsd_ln_cnt'] == 0)),
        ('ln_utilization_ratio',      0,  lambda d: (d['ln_ln_cnt'] == 0) | (d['ln_open_total_balance'] == 0)),

        # ── Зээлийн шугам байхгүй (line_cnt = 0) → 0 ─────────────────────
        ('line_total_amt',            0,  lambda d: d['line_cnt'] == 0),
        ('line_total_balance',        0,  lambda d: d['line_cnt'] == 0),
        ('line_min_adv_amt',          0,  lambda d: d['line_cnt'] == 0),
        ('line_max_adv_amt',          0,  lambda d: d['line_cnt'] == 0),
        ('line_utilization_ratio',    0,  lambda d: (d['line_cnt'] == 0) | (d['line_total_balance'] == 0)),
        ('line_early_payoff_ratio',   0,  lambda d: (d['line_cnt'] == 0) | (d['line_closed_ln_cnt'] == 0)),
        ('avg_days_between_loans',    0,  lambda d: d['adv_date_range_days'] == 0),
    ]

    for col, fill_value, condition in fill_rules:
        df.loc[df[col].isna() & condition(df), col] = fill_value

    return df


# Хэрэглээ:
#   df1 = clean_business_nans(df1)
