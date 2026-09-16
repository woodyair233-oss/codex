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
