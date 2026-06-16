# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Төслийн тойм

Энэ нь Монголын санхүүгийн байгууллагад зориулсан **зээлийн скорингийн систем хөгжүүлэх төсөл** юм. ZMS (Монголын зээлийн мэдээллийн товчоо)-ийн өгөгдлөөс уламжлалт PDO (Points-to-Double-the-Odds) аргачлалаар скоркарт байгуулдаг.

## Орчин тохируулах

```bash
pip install -r requirements.txt
```

`optbinning` суулгаж чадахгүй тохиолдолд `pd.qcut` дамжуулан автоматаар орлуулна.

## Notebook ажиллуулах дараалал

Хоёр notebook дараалан ажилладаг:

**1. `olgolt_nb.ipynb` — Өгөгдөл бэлтгэл**
```
jupyter notebook olgolt_nb.ipynb
```

**2. `scorecard_pipeline_v2 (3).ipynb` — Скоркарт хоолой**
```
jupyter notebook "scorecard_pipeline_v2 (3).ipynb"
```

## Өгөгдлийн зам

Notebook-ууд дахь файлын зам **хэрэглэгчийн машинд тааруулан өөрчлөх шаардлагатай**:

| Notebook | Одоогийн зам | Засах хэрэгтэй хэсэг |
|----------|-------------|----------------------|
| `olgolt_nb.ipynb` | `C:\Users\Owner\ZMS_HUR_data..._v3.csv` | Файл уншдаг эсийг олж замыг шинэчил |
| `scorecard_pipeline_v2` | `C:\Users\Owner\` | Step 1-ийн Data Load эсийг шинэчил |

Өгөгдлийн файл: `Data\ZMS_HUR_data202606081515_v3.csv` — 58,658 мөр × 86 багана

## Архитектур ба урсгал

```
ZMS өгөгдөл (CSV)
      ↓
olgolt_nb.ipynb  ←── Цалин, зээл, зээлийн шугамын нөхөх утга тооцоолол
                      is_sain_dur тэмдэглэгээ үүсгэх
                      Цаг хугацааны шүүлтүүр (90 хоног)
      ↓
Цэвэрлэсэн DataFrame (57,127 мөр × 81 багана)
      ↓
scorecard_pipeline_v2.ipynb
  ├─ АЛХАМ 1: Тохиргоо ба өгөгдөл ачааллах
  ├─ АЛХАМ 2: NZV болон >60% хоосон баганыг хасах
  ├─ АЛХАМ 3: IQR аргаар outlier winsorize хийх (1%–99%)
  ├─ АЛХАМ 4: 15 fe_* feature инженерчлэл
  ├─ АЛХАМ 5–6: OptimalBinning → IV шүүлтүүр (0.02–0.5) → |r|>0.85 корреляц хасах → VIF≤10
  ├─ АЛХАМ 7: WoE хувиргалт (<col>_woe баганууд)
  ├─ АЛХАМ 8: LogisticRegression (5-fold CV, C∈[0.01–5.0]) + sm.Logit p-утгын тооцоолол
  ├─ АЛХАМ 9: PDO скор хөрвүүлэлт (BASE=600, PDO=20, BASE_ODDS=50)
  ├─ АЛХАМ 10: PSI тогтвортой байдлын шалгалт
  └─ АЛХАМ 11: 3 зорилтот хувьсагчийн харьцуулалт → joblib хадгалалт
```

### `run_scorecard_pipeline` функц

`scorecard_pipeline_v2`-ын гол функц. Гурван зорилтод давтагдан ажилладаг:

```python
run_scorecard_pipeline(df_clean, target, other_targets, random_state=42, test_size=0.3)
# Буцаах: binning, model, scores, metrics, predictions агуулсан dict
```

## Зорилтот хувьсагчид

| Хувьсагч | Тодорхойлолт | Муу хувь |
|----------|-------------|----------|
| `30+` | 30+ хоног хугацаа хэтэрсэн | 14.2% |
| `15+` | 15+ хоног хугацаа хэтэрсэн | 21.4% |
| `before_first_close_30+` | Анхны зээл хаагдахаас өмнөх 30+ ХХХ | 5.0% |

## Мэдэгдэж буй алдаа

`scorecard_pipeline_v2 (3).ipynb` дотор хоёр эс амжилтгүй ажилладаг:

1. **`KeyError: 'fe_features'`** — Олон зорилтот харьцуулалтын блок дахь алдаа
2. **`NameError: name 'comp_df'`** — Шилдэг загвар хадгалах блок дахь алдаа
3. **joblib хадгалах код тайлбар болгосон** — Загвар хадгалахын тулд тайлбарыг арилгах

## Гол сангууд

| Сан | Зориулалт |
|-----|-----------|
| `optbinning` | OptimalBinning, BinningProcess — IV ба WoE тооцоолол |
| `statsmodels` | sm.Logit (p-утга), VIF тооцоолол |
| `scikit-learn` | LogisticRegression, CV, метрик |
| `joblib` | Загвар серализаци |
| `scipy.stats` | chi2_contingency, ks_2samp |
