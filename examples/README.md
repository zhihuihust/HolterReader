# HolterReader Showcase Cases (Clinical 3-Lead + Icentia11k 1-Lead + LTAFDB 2-Lead)

This directory contains **18 ready-to-run showcase cases** spanning all three evaluation datasets in the paper, together with reference beat annotations (offline evaluation only), Hierarchical Evidence Trees (`het_tree.json`), English primary figures/reports (`het_rr_trend.png`, `report.pdf`), preserved Chinese counterparts (`het_rr_trend_zh.png`, `report_zh.pdf`), beat-level predictions (`combined_leaf_beats.csv.gz`), and verified metrics (`evaluation_summary.json`).

---

## 1. Clinical 3-Lead 24h Holter EDF (De-identified) — 3 Cases (Mean Acc 99.19%)

| Case | Clinical Profile | Matched Beats | HET (Nodes / Leaves / Depth) | Accuracy | Primary Arrhythmia Metrics | Figures & Reports |
| --- | --- | :---: | :---: | :---: | --- | --- |
| `Case_01` | Paroxysmal AF + PAC + Nocturnal Sinus | 95,444 | 14 / 10 / 3 | **99.18%** | Af F1 **99.33%** · S F1 **87.92%** (P 93.29% / R 83.14%) · N F1 99.54% | [HET (EN)](Case_01/results/het_rr_trend.png) · [HET (ZH)](Case_01/results/het_rr_trend_zh.png) · [PDF (EN)](Case_01/results/report/report.pdf) · [PDF (ZH)](Case_01/results/report/report_zh.pdf) |
| `Case_02` | Multi-Episode Frequent Unifocal PVC (7 Bursts) | 84,848 | 28 / 16 / 4 | **99.79%** | V F1 **99.61%** (P 99.98% / R 99.24%) · N F1 99.91% | [HET (EN)](Case_02/results/het_rr_trend.png) · [HET (ZH)](Case_02/results/het_rr_trend_zh.png) · [PDF (EN)](Case_02/results/report/report.pdf) · [PDF (ZH)](Case_02/results/report/report_zh.pdf) |
| `Case_03` | Diurnal Intermittent + Sustained Nocturnal PVC | 122,898 | 20 / 13 / 5 | **98.59%** | V F1 **98.09%** (P 100.00% / R 96.25%) · N F1 99.45% | [HET (EN)](Case_03/results/het_rr_trend.png) · [HET (ZH)](Case_03/results/het_rr_trend_zh.png) · [PDF (EN)](Case_03/results/report/report.pdf) · [PDF (ZH)](Case_03/results/report/report_zh.pdf) |

---

## 2. Icentia11k (1-Lead, 250 Hz, 30-min Segments) — 10 Cases (Mean Acc 99.35%)

Selected from evaluated PhysioNet Icentia11k subjects covering sinus rhythm, frequent PACs, frequent PVCs, and sustained AF/AFL:

| Record | Clinical Profile | Leaves | Accuracy | Key Class F1 | Artifacts |
| --- | --- | :---: | :---: | --- | --- |
| `icentia11k/p00259_s00` | Sinus + Frequent PACs | 3 | **99.85%** | **S F1 94.1%** · N 99.9% | [HET (EN)](icentia11k/p00259_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00259_s00/results/evaluation_summary.json) |
| `icentia11k/p00009_s00` | Sinus + Frequent PVCs | 3 | **99.64%** | **V F1 88.5%** · N 99.9% | [HET (EN)](icentia11k/p00009_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00009_s00/results/evaluation_summary.json) |
| `icentia11k/p00230_s00` | Sustained AF/AFL | 1 | **99.37%** | **Af F1 99.7%** | [HET (EN)](icentia11k/p00230_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00230_s00/results/evaluation_summary.json) |
| `icentia11k/p00119_s00` | Sustained AF/AFL | 1 | **99.34%** | **Af F1 99.7%** | [HET (EN)](icentia11k/p00119_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00119_s00/results/evaluation_summary.json) |
| `icentia11k/p00060_s00` | Sustained AF/AFL (2,245 beats) | 1 | **98.98%** | **Af F1 99.5%** | [HET (EN)](icentia11k/p00060_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00060_s00/results/evaluation_summary.json) |
| `icentia11k/p00075_s00` | Sustained AF/AFL (5,053 beats) | 1 | **97.33%** | **Af F1 98.6%** | [HET (EN)](icentia11k/p00075_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00075_s00/results/evaluation_summary.json) |
| `icentia11k/p00026_s00` | Stable Sinus Rhythm | 1 | **100.00%** | N 100.0% | [HET (EN)](icentia11k/p00026_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00026_s00/results/evaluation_summary.json) |
| `icentia11k/p00013_s00` | Stable Sinus Rhythm | 1 | **99.92%** | N 100.0% | [HET (EN)](icentia11k/p00013_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00013_s00/results/evaluation_summary.json) |
| `icentia11k/p00016_s00` | Sinus + Rare PVCs | 1 | **99.87%** | N 100.0% | [HET (EN)](icentia11k/p00016_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00016_s00/results/evaluation_summary.json) |
| `icentia11k/p00207_s00` | Sinus + Rare Ectopy | 1 | **99.19%** | N 99.6% | [HET (EN)](icentia11k/p00207_s00/results/het_rr_trend.png) · [Metrics](icentia11k/p00207_s00/results/evaluation_summary.json) |

---

## 3. LTAFDB (2-Lead, 128 Hz, 20–26 h Recordings) — 5 Cases (Mean Acc 97.15%)

Top 5 representative PhysioNet LTAFDB full-length recordings covering sustained AF, multi-phase sinus, paroxysmal AF, and tri-class AF + frequent PVC + sinus (~500k beats total):

| Record | Clinical Profile | Leaves | Accuracy | Key Class F1 | Artifacts |
| --- | --- | :---: | :---: | --- | --- |
| `ltafdb/ltafdb_12` | Sustained AF/AFL (24.1h) | 1 | **99.65%** | **Af F1 99.8%** (`U = 0`) | [HET (EN)](ltafdb/ltafdb_12/results/het_rr_trend.png) · [Metrics](ltafdb/ltafdb_12/results/evaluation_summary.json) |
| `ltafdb/ltafdb_08` | Multi-Phase Sinus + Ectopy (25.8h) | 11 | **98.53%** | **N F1 99.5%** | [HET (EN)](ltafdb/ltafdb_08/results/het_rr_trend.png) · [Metrics](ltafdb/ltafdb_08/results/evaluation_summary.json) |
| `ltafdb/ltafdb_00` | Paroxysmal AF + Sinus + PVCs (21.0h) | 7 | **98.15%** | **N F1 99.3% · Af F1 95.3%** | [HET (EN)](ltafdb/ltafdb_00/results/het_rr_trend.png) · [Metrics](ltafdb/ltafdb_00/results/evaluation_summary.json) |
| `ltafdb/ltafdb_06` | Paroxysmal AF + PACs + Sinus (25.3h) | 5 | **95.20%** | **N F1 97.4% · Af F1 93.7%** | [HET (EN)](ltafdb/ltafdb_06/results/het_rr_trend.png) · [Metrics](ltafdb/ltafdb_06/results/evaluation_summary.json) |
| `ltafdb/ltafdb_13` | Paroxysmal AF + PVCs + Sinus (19.9h) | 4 | **94.23%** | **N 96.1% · V 88.0% · Af 90.9%** | [HET (EN)](ltafdb/ltafdb_13/results/het_rr_trend.png) · [Metrics](ltafdb/ltafdb_13/results/evaluation_summary.json) |

---

## One-Click Reproduction

```bash
# Clinical 3-lead EDF
gunzip -k examples/Case_01/recording.edf.gz
python run_holter_reader.py --recording examples/Case_01/recording.edf --out out/case_01

# Icentia11k 1-lead WFDB
python run_holter_reader.py --recording examples/icentia11k/p00259_s00/record.hea --out out/p00259_s00 --skip-report
python -m holter_reader.evaluation.evaluate_case out/p00259_s00/leaf_resolution examples/icentia11k/p00259_s00/annotations.csv

# LTAFDB 2-lead WFDB
gunzip -k examples/ltafdb/ltafdb_00/00.dat.gz
python run_holter_reader.py --recording examples/ltafdb/ltafdb_00/00.hea --out out/ltafdb_00 --skip-report
python -m holter_reader.evaluation.evaluate_case out/ltafdb_00/leaf_resolution examples/ltafdb/ltafdb_00/annotations.csv
```

All clinical EDF headers, filenames, JSON outputs, and exported HTML/PDF reports are completely de-identified.
