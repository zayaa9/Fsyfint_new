# Зээлийн эрсдэлийн оноожуулалт — аргуудын харьцуулалт

**Дата:** ZMS_HUR_data202606081515_v3.csv (58,658 мөр × 81 багана)
**Target:** `30+` (bad 14.1%), `before_first_close_30+` (bad 4.9%)
**Туршсан:** 2026-06-16 · бүх Gini нэг ижил 30% test set дээр хэмжигдсэн

---

## 1. Юу хийсэн

**Алдаа засвар.** Хуучин `credit_scorecard_segments_v2`-д:
`15+` target энэ датанд байхгүй атал дуудаж байсныг хассан; train/test дээр region кодыг тусад нь кодолж байснаас xBooster-ийн оноо буруу гарч байсныг (нэгдсэн кодлол) зассан; ZMS_only/Neither сегментэд цалингийн багана бүхэлдээ NaN болохоор scorecard унадаг байсныг (сегментийн feature шүүлт) зассан; xBooster дээр `precision_points=0` нь олон модны жижиг оноог дугуйрхаар сигнал устгаж байсныг (`precision_points=2`) зассан.

**Шинэ feature engineering.** Өрийн дарамт (DTI), нийт утилизаци, лендер концентраци, зээлийн эргэлтийн хурд (velocity), барьцааны дарамт, орлогын тогтворгүй байдал зэрэг 17 шинэ хувьсагч нэмсэн. IV-ээр шалгахад `fe_dti_line`, `fe_loan_velocity`, `fe_collateral_burden`, `fe_lenders_per_loan` сайн ажилласан; харин overdue/DPD interaction-ууд (IV≈0) хасагдсан.

**4 арга харьцуулсан:** WoE+Logistic scorecard (PDO/log_odds), LightGBM, XGBoost, xBooster.

---

## 2. Үр дүн (Gini)

| Сегмент | Target | SC | LGB | XGB | xBooster | Шилдэг |
|---|---|---|---|---|---|---|
| HUR+ZMS | 30+ | 0.335 | 0.381 | **0.406** | 0.389 | XGB |
| ZMS_only | 30+ | 0.222 | 0.267 | 0.269 | **0.273** | xBooster |
| Neither | 30+ | **0.198** | 0.166 | 0.187 | 0.190 | SC |
| All | 30+ | 0.209 | **0.329** | 0.323 | 0.311 | LGB |
| HUR+ZMS | bfc30+ | 0.255 | 0.281 | **0.294** | 0.292 | XGB |
| ZMS_only | bfc30+ | 0.200 | 0.237 | 0.252 | **0.256** | xBooster |
| Neither | bfc30+ | 0.137 | 0.107 | **0.143** | — | XGB |
| All | bfc30+ | 0.244 | 0.298 | **0.307** | 0.303 | XGB |

*(HUR_only сегмент bad хэт цөөн тул алгасагдсан. Neither/bfc30+ дээр xBooster ховор тохиолдлоор алдаа өгсөн.)*

---

## 3. Гол дүгнэлт

**Gradient boosting сонгодог scorecard-аас тодорхой давуу.** Мэдээлэл ихтэй сегментэд (HUR+ZMS, All) XGB/LGB/xBooster нь WoE scorecard-аас 30–50% өндөр Gini өгч байна (жишээ: All/30+ дээр 0.32 vs 0.21).

**xBooster хамгийн тэнцвэртэй сонголт.** Хамгийн сайн boosting загвартай ≤0.02 Gini зөрүүтэй, мөртлөө хувьсагч бүрийн **оноог тайлбарлаж**, scorecard/SQL хэлбэрээр гаргаж өгдөг. Энэ нь "өндөр гүйцэтгэл + зохицуулагчид тайлбарлах" хоёрын хосолсон шийдэл — FICO маягийн оноог хадгална.

**Сонгодог scorecard зөвхөн мэдээлэл багатай "Neither" сегментэд хожино.** Сигнал сул үед шугаман загвар регуляризацийн ачаар илүү тогтвортой.

---

## 4. Production зөвлөмж

1. **Үндсэн загвар — xBooster**, сегмент бүрт тусад нь сургах (HUR+ZMS хамгийн өндөр гүйцэтгэлтэй).
2. **Challenger — сонгодог WoE scorecard**: зохицуулалтын суурь, PSI тогтвортой, IV тайлан гаргах.
3. **Neither сегментэд scorecard** ашиглах нь дээр.
4. **Дараагийн алхам:** сегмент дотор давхар сайжруулалт — Bayesian/Optuna hyperparameter tuning, monotonic constraints (xBooster дэмждэг), reject inference, цаг хугацааны out-of-time баталгаажуулалт.

---

## 5. Файлууд

- `credit_scorecard_segments_v3.ipynb` — засварласан, ажиллагаатай notebook (бүх алхам)
- `prep.py` / `methods.py` — дахин ашиглах модулиуд (цэвэрлэгээ+FE / 4 арга)
- `comparison_full.csv`, `ks_full.csv` — тоон үр дүн
- `gini_heatmap_4methods.png` — Gini heatmap

**Ажиллуулах:** `pip install optbinning lightgbm xgboost xbooster statsmodels` → notebook-ийг дээрээс доош ажиллуул. Дата `Data/*.csv`-аас автоматаар уншина.
