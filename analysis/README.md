# 吻合口瘘内镜治疗分析（Anastomotic-leak endoscopic therapy analysis）

Analysis pipeline for a single-centre registry of colorectal anastomotic leaks managed endoscopically
(n = 120 rows, 104 in the analysis cohort). Patient-level data (raw xlsx and `coded.csv`) contain PHI and are
**not** committed; only scripts, aggregated tables, figures and the report are.

```
python3 01_clean.py   <raw.xlsx> coded.csv        # parse free text -> coded variables (PHI stays local)
python3 02_analyze.py coded.csv out               # stats, figures, summary.json
python3 03_export_xlsx.py out results_workbook.xlsx
python3 04_report.py  out report.html
```

* `results/` – tables 1–7 (CSV), LASSO coefficients, nomogram points
* `figures/` – forest plot, ROC, calibration, LARS by group, healing by modality
* `report.html` – full report (Chinese) with embedded figures and references
* `results_workbook.xlsx` – all tables + variable dictionary

Key caveat: the "性生活评分" column duplicates the "lars评分" column in 90/91 paired rows; sexual-function
results are therefore not independent evidence.

## Matched-cohort study (B1)

`match_1to3.py` selects 1:3 matched no-leak controls for endoscopically salvaged leak patients
(exact: sex, neoadjuvant RT, anastomosis stratum; calipers: anastomosis ±2 cm, age ±5 y, surgery year ±1;
relaxation to ±8 y / ±2 y flagged). Fixed seed, cases processed in random order, balance table printed.

```
python3 match_1to3.py cases.csv controls.csv matched_sets.csv --ratio 3 --seed 2026
```
