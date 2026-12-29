<div align="center">

# HolterReader

### Agentic Long-Horizon Evidence Reasoning for Automated Holter ECG Analysis

**Jiafeng Qiu\***, **Zhihui Fan\***, **Siyuan Yan**, **Gang Shen†**  
*School of Software Engineering, Huazhong University of Science and Technology*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#installation--controller-setup)
[![Signals](https://img.shields.io/badge/ECG%20Input-1%2F2%2F3--Lead%20EDF%20%26%20WFDB-0D9488?style=flat-square)](#one-click-quickstart)
[![Showcase](https://img.shields.io/badge/Showcase%20Cases-18%20Ready--to--Run-2563EB?style=flat-square)](#showcase-benchmarks-18-cases)
[![Tests](https://img.shields.io/badge/Offline%20Tests-220%20Passing-16A34A?style=flat-square)](#offline-evaluation--tests)
[![Output](https://img.shields.io/badge/Reports%20%26%20Plots-EN%20%7C%20ZH-D97706?style=flat-square)](#bilingual-plots--reports)

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-visual-showcase">Visual Showcase</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-installation--controller-setup">Installation</a> •
  <a href="#-one-click-quickstart">Quickstart</a> •
  <a href="#-showcase-benchmarks-18-cases">Benchmarks</a> •
  <a href="#-ablation-studies-table-4">Ablations</a> •
  <a href="#-citation">Citation</a>
</p>

</div>

---

## 📖 Overview

Automated analysis of full-length 24-hour Holter ECG recordings is difficult because clinically important arrhythmias are sparse, temporally heterogeneous, and strongly dependent on long-range rhythm context. Conventional pipelines slice recordings into fixed windows, which can fragment episodes, lose cross-segment context, and break record-level consistency.

**HolterReader** formulates full-length Holter ECG interpretation and structured report generation as **agentic long-horizon evidence reasoning**. At its core is a dynamic **Hierarchical Evidence Tree (HET)** that serves as structured agent memory across temporal scales and supports bidirectional reasoning:

- **Top-Down Adaptive Exploration (ATE)**: Dynamically allocates finer temporal resolution and specialized tools to transitional, event-dense, or AF-like intervals while keeping stable sinus regions compact.
- **Leaf-Level Evidence Resolution**: Combines morphology clustering, RR-trend visual reasoning, bimodal prematurity analysis, and physiological P/PR/QRS verification into beat- and episode-level evidence.
- **Bottom-Up Evidence Aggregation (BEA)**: Reconciles cross-boundary events and integrates quantitative and temporal statistics from leaves up to the root.
- **Evidence-Grounded Reporting**: Produces traceable clinical reports (HTML & vector PDF) linking every claim to quantitative metrics, temporal spans, and verified ECG strips.

> [!NOTE]
> **Key Empirical Findings (Paper)**: Across **1,076 clinical Holter recordings** and **two public long-term ECG benchmarks** (Icentia11k & LTAFDB), HolterReader outperforms clinical analysis software, ECG multimodal LLMs, and conventional classifiers on their respective tasks. In a clinical workflow study, it reduced mean review time from **16.05 min → 7.44 min** (**-53.6%**) and improved mean report quality from **5.08/10 → 8.31/10** (**+63.6%**).

---

## 🖼️ Visual Showcase

Every showcase case below is included in full under [`examples/`](examples/README.md) with raw signal files (de-identified EDF or native WFDB), Hierarchical Evidence Trees, beat-level predictions, and bilingual HTML/PDF clinical reports.

<div align="center">
  <img src="examples/Case_01/results/het_rr_trend.png" alt="Case_01 Hierarchical Evidence Tree" width="98%" />
  <br />
  <em><b>Clinical Case 01 (21.3 h, 3-Lead EDF)</b> — Paroxysmal AF + PAC Bursts + Nocturnal Sinus Recovery · 10 leaves (depth 3) · <b>99.18% Accuracy</b> · Af F1 <b>99.33%</b> · S F1 <b>87.92%</b> · <a href="examples/Case_01/results/report/report.pdf">Report PDF (EN)</a> · <a href="examples/Case_01/results/report/report_zh.pdf">PDF (ZH)</a></em>
</div>

<br />

<table>
  <tr>
    <td width="50%" align="center">
      <img src="examples/Case_02/results/het_rr_trend.png" alt="Case_02 HET" width="100%" />
      <br />
      <b>Clinical Case 02 (24 h, 3-Lead)</b><br />
      Multi-Episode Unifocal PVC (7 Bursts) · 16 leaves (d=4)<br />
      <b>99.79% Acc</b> · V F1 <b>99.61%</b> · <a href="examples/Case_02/results/report/report.pdf">PDF (EN)</a>
    </td>
    <td width="50%" align="center">
      <img src="examples/Case_03/results/het_rr_trend.png" alt="Case_03 HET" width="100%" />
      <br />
      <b>Clinical Case 03 (24 h, 3-Lead)</b><br />
      Diurnal Intermittent + Nocturnal PVC · 13 leaves (d=5)<br />
      <b>98.59% Acc</b> · V F1 <b>98.09%</b> · <a href="examples/Case_03/results/report/report.pdf">PDF (EN)</a>
    </td>
  </tr>
</table>

<details>
<summary><b>Click to view public 2-lead LTAFDB & 1-lead Icentia11k HET examples</b></summary>
<br />
<table>
  <tr>
    <td width="50%" align="center">
      <img src="examples/ltafdb/ltafdb_00/results/het_rr_trend.png" alt="LTAFDB 00 HET" width="100%" />
      <br />
      <b>LTAFDB <code>ltafdb_00</code> (21.0 h, 2-Lead WFDB)</b><br />
      Paroxysmal AF + Sinus + PVCs · 7 leaves · <b>98.15% Acc</b> · Af F1 <b>95.3%</b>
    </td>
    <td width="50%" align="center">
      <img src="examples/icentia11k/p00259_s00/results/het_rr_trend.png" alt="Icentia11k p00259 HET" width="100%" />
      <br />
      <b>Icentia11k <code>p00259_s00</code> (30 min, 1-Lead WFDB)</b><br />
      Sinus + Frequent PACs · 3 leaves · <b>99.85% Acc</b> · S F1 <b>94.1%</b>
    </td>
  </tr>
</table>
</details>

---

## 🏗️ Architecture

HolterReader coordinates an **LLM Controller**, an **Analysis Workspace** (Data Repository $\mathcal{R}$ + Hierarchical Evidence Tree $\mathcal{T} = (V, E_h, E_t)$), and a Python **ECG Tool Set**:

```mermaid
flowchart LR
    A["Full-Length Holter ECG<br/>(1/2/3-Lead EDF or WFDB)"] --> B["Stage 1: Preprocessing<br/>R-Peak, RR & SQI"]
    B --> C["Stage 2: Top-Down ATE<br/>SPLIT / CONFIRM_LEAF / TERMINATE"]
    C --> D["Stage 3: Leaf Resolution<br/>Morphology + RR + P/PR/QRS + AF"]
    D --> E["Stage 4: Bottom-Up BEA<br/>Cross-Boundary Reconciliation"]
    E --> F["Stage 5: Grounded Report<br/>JSON + HTML + Vector PDF"]
    C <--> W[("Analysis Workspace<br/>Data Repository R + HET T")]
    D <--> W
    E <--> W
```

<details>
<summary><b>Paper-to-Code Module Map & Key Operational Settings</b></summary>

| Paper Component | Implementation (`holter_reader/`) | Core Responsibility |
| --- | --- | --- |
| Preprocessing | `preprocessing.recording_reader`, `preprocessing.processing` | Read EDF & WFDB signals (1–3 leads), detect R peaks, compute RR & SQI |
| Analysis Workspace | `workspace.repository`, `workspace.het`, `workspace.data` | Persist artifacts $\mathcal{R}$, HET nodes $v_i = (I_i, h_i, e_i, r_i)$, and interval slices |
| Regional Tool Set | `tools.regional_tools`, `tools.evidence`, `exploration.plots` | `get_signal_quality`, `get_rr_trend`, `get_lorenz_plot`, `get_rr_summary`, `get_hr_summary`, `get_event_density` |
| Adaptive Temporal Exploration (ATE, Eqs. 1–2) | `exploration.ate_agent`, `exploration.ate_llm` | Multimodal top-down tree construction, tool invocation, and leaf consolidation |
| Leaf-Level Evidence Resolution (Eqs. 3–4) | `leaf_resolution.resolver`, `leaf_resolution.af_resolver`, `leaf_resolution.provider`, `leaf_resolution.event_state` | Morphology clustering, RR trend review, bimodal valley splitting, P/PR/QRS origin checks, visual reflection |
| Leaf Analytical Tools | `leaf_resolution.leaf_tools`, `leaf_resolution.beat_tools`, `leaf_resolution.rr_evidence`, `tools.feature_extractor`, `tools.template_qrs` | Local RR evidence charts, fused-template QRS envelope recovery, peak integrity checks |
| Rhythm Event Construction | `tools.event_stats`, `preprocessing.beat_stats`, `aggregation.evidence_tools` | Episode counts, durations, burdens, and traceable beat/strip links |
| Bottom-Up Evidence Aggregation (BEA, Eqs. 5–6) | `aggregation.aggregator`, `aggregation.reconciliation`, `aggregation.aggregation_llm` | Hierarchical reconciliation of child events and parent summary updates |
| Holter Finding Schema & Reporting (Eq. 7) | `reporting.candidates`, `reporting.evidence`, `reporting.sections`, `reporting.structured_report`, `reporting.finalize`, `reporting.report_checks`, `reporting.report_export`, `reporting.vector_pdf` | Finding selection, strip verification, claim grounding, and EN/ZH HTML + vector PDF export |
| Offline Evaluation | `evaluation.evaluate_leaf`, `evaluation.evaluate_case` | One-to-one beat alignment (80 ms tolerance) and per-class precision/recall/F1 |

**Key Default Parameters**

| Stage | Parameter | Default | Description |
| --- | --- | :---: | --- |
| ATE | `--ate-max-rounds` / `--max-depth` / `--min-node-minutes` | `20` / `5` / `5.0` | Interaction cap, max tree depth, and minimum split scale |
| ATE | `--ate-workers` / `--consolidate-leaves` | `1` / enabled | Depth-first temporal traversal (`--ate-workers 6` enables parallel queue); merges adjacent same-label leaves |
| Leaf | `--leaf-max-rounds` / context compaction | `50` / `45k` tokens | Batched actions (up to 6 actions, 4 RR charts/turn), prefix caching, visual reflection |
| Evaluation | Matching tolerance | `80 ms` | One-to-one beat matching across `N`, `S`, `V`, `Af` (`U` counts against accuracy) |

</details>

---

## 🛠️ Installation & Controller Setup

Requires **Python 3.10+**. Run from the repository root:

```bash
git clone https://github.com/hustselab511/HolterReader.git
cd HolterReader
python -m pip install -e .

# Optional: install test dependencies
python -m pip install -e '.[test]'
```

### Configure an OpenAI-Compatible LLM Controller

Before running live inference, configure your own multimodal OpenAI-compatible Chat Completions endpoint via environment variables (no credentials or default model names are hardcoded in the repository):

```bash
export HOLTER_READER_API_KEY="your-api-key"
export HOLTER_READER_BASE_URL="https://your-endpoint/v1"
export HOLTER_READER_MODEL="your-model-name"
```

- Override at runtime with `--model`, `--base-url`, and `--api-key-env` (pass the **environment variable name**, default `HOLTER_READER_API_KEY`).
- The full workflow requires multimodal vision input, streaming, tool calling, and JSON responses. Offline stages (preprocessing, evaluation, unit tests) require no API configuration.

---

## 🚀 One-Click Quickstart

The unified CLI (`run_holter_reader.py` or installed `holter-reader`) supports **1-, 2-, and 3-lead EDF and WFDB recordings** out of the box:

```bash
# 1. Clinical 3-lead 24h Holter EDF (full pipeline + HTML/PDF report)
gunzip -k examples/Case_01/recording.edf.gz
python run_holter_reader.py --recording examples/Case_01/recording.edf --out out/case_01

# 2. Public 1-lead Icentia11k WFDB (no decompression needed)
python run_holter_reader.py --recording examples/icentia11k/p00259_s00/record.hea --out out/icentia_p00259 --skip-report

# 3. Public 2-lead 24h LTAFDB WFDB
gunzip -k examples/ltafdb/ltafdb_00/00.dat.gz
python run_holter_reader.py --recording examples/ltafdb/ltafdb_00/00.hea --out out/ltafdb_00 --skip-report
```

Useful workflow flags:
- `--resume` — resume an interrupted run from saved stage checkpoints
- `--retry-unresolved` — archive and retry incomplete leaf attempts
- `--beats-csv <path>` / `--het-tree <path>` — start directly from saved preprocessing or HET artifacts
- `--skip-report` — stop after Bottom-Up Aggregation

### Bilingual Plots & Reports

All controller prompts, HET figures (`het_rr_trend.png`), and exported reports (`report.html`, `report.pdf`) default to **English**. Chinese output remains supported without overwriting English files:

```bash
python run_holter_reader.py --recording examples/Case_01/recording.edf --out out/case_01 \
  --plot-language zh --report-language zh
```

Chinese report exports are written to `report_zh.html` and `report_zh.pdf`.

<details>
<summary><b>Run Individual Stages & Lead Selection Details</b></summary>

```bash
python run_preprocess.py      --recording recording.edf --out out/preprocessing
python run_ate.py             --recording recording.edf --beats-csv out/preprocessing/preprocess_beats.csv --out out/exploration
python run_leaf_resolution.py --het-tree out/exploration/het_tree.json --out out/leaf_resolution
python run_aggregation.py     --het-tree out/exploration/het_tree.json --leaf-dir out/leaf_resolution --out out/aggregation
python run_report.py          --het-tree out/exploration/het_tree.json --leaf-beats out/leaf_resolution/combined_leaf_beats.csv \
                              --aggregated-het out/aggregation/aggregated_het.json --out out/report
```

- **Channel mapping**: Clinical EDFs with `ECG_CH1/2/3` map `V5 → ECG_CH1`, `aVR → ECG_CH2`, `V1 → ECG_CH3`. Other 1–3 lead EDF/WFDB recordings use the first 1–3 channels in file order (duplicate names are disambiguated as `ECG_1`, `ECG_2`, etc.) and can be overridden via `--primary-lead`, `--v1-lead`, and `--avr-lead`.
- **Schemas**: `holter_reader_het_v1`, `holter_reader_ate_decision_v1`, `holter_reader_leaf_decision_v1`, `holter_reader_leaf_trace_v1`, `holter_reader_aggregation_v1`, and `holter_reader_report_v1`.

</details>

---

## 📊 Showcase Benchmarks (18 Cases)

All **18 showcase recordings** across all three datasets are packaged under [`examples/`](examples/README.md) with reference annotations (for offline evaluation only), HET trees, beat-level predictions, and metrics:

| Dataset | Format & Leads | Duration | Packaged Cases | Mean Accuracy | Highlighted Class F1 |
| --- | :---: | :---: | :---: | :---: | --- |
| **Clinical Holter (De-identified)** | 3-Lead EDF (200 Hz) | ~21–24 h | **3** | **99.19%** | Af **99.33%** · V **99.61% / 98.09%** · S **87.92%** |
| **Icentia11k (PhysioNet)** | 1-Lead WFDB (250 Hz) | 30 min | **10** | **99.35%** | Af **99.7%** · S **94.1%** · V **88.5%** · N **100.0%** |
| **LTAFDB (PhysioNet)** | 2-Lead WFDB (128 Hz) | 20–26 h | **5** | **97.15%** | Af **99.8%** · N **99.5%** · V **88.0%** |

### Clinical 3-Lead 24h Showcase

| Case | Clinical Profile | Matched Beats | HET (Nodes / Leaves / Depth) | Accuracy | Primary Arrhythmia Metrics | Artifacts |
| --- | --- | :---: | :---: | :---: | --- | --- |
| [`Case_01`](examples/Case_01) | Paroxysmal AF + PAC + Nocturnal Sinus | 95,444 | 14 / 10 / d=3 | **99.18%** | Af F1 **99.33%** · S F1 **87.92%** (P 93.29% / R 83.14%) | [HET](examples/Case_01/results/het_rr_trend.png) · [PDF (EN)](examples/Case_01/results/report/report.pdf) · [PDF (ZH)](examples/Case_01/results/report/report_zh.pdf) |
| [`Case_02`](examples/Case_02) | Multi-Episode Frequent Unifocal PVC (7 Bursts) | 84,848 | 28 / 16 / d=4 | **99.79%** | V F1 **99.61%** (P 99.98% / R 99.24%) · N F1 99.91% | [HET](examples/Case_02/results/het_rr_trend.png) · [PDF (EN)](examples/Case_02/results/report/report.pdf) · [PDF (ZH)](examples/Case_02/results/report/report_zh.pdf) |
| [`Case_03`](examples/Case_03) | Diurnal Intermittent + Sustained Nocturnal PVC | 122,898 | 20 / 13 / d=5 | **98.59%** | V F1 **98.09%** (P 100.00% / R 96.25%) · N F1 99.45% | [HET](examples/Case_03/results/het_rr_trend.png) · [PDF (EN)](examples/Case_03/results/report/report.pdf) · [PDF (ZH)](examples/Case_03/results/report/report_zh.pdf) |

<details>
<summary><b>Full Public Benchmark Tables (10 Icentia11k + 5 LTAFDB Cases)</b></summary>

#### Icentia11k (1-Lead, 250 Hz, 30 min — Mean Acc 99.35%)

| Record | Clinical Profile | Leaves | Accuracy | Key Class F1 | Artifacts |
| --- | --- | :---: | :---: | --- | --- |
| `p00259_s00` | Sinus + Frequent PACs | 3 | **99.85%** | **S F1 94.1%** · N 99.9% | [HET](examples/icentia11k/p00259_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00259_s00/results/evaluation_summary.json) |
| `p00009_s00` | Sinus + Frequent PVCs | 3 | **99.64%** | **V F1 88.5%** · N 99.9% | [HET](examples/icentia11k/p00009_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00009_s00/results/evaluation_summary.json) |
| `p00230_s00` | Sustained AF/AFL | 1 | **99.37%** | **Af F1 99.7%** | [HET](examples/icentia11k/p00230_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00230_s00/results/evaluation_summary.json) |
| `p00119_s00` | Sustained AF/AFL | 1 | **99.34%** | **Af F1 99.7%** | [HET](examples/icentia11k/p00119_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00119_s00/results/evaluation_summary.json) |
| `p00060_s00` | Sustained AF/AFL (2,245 beats) | 1 | **98.98%** | **Af F1 99.5%** | [HET](examples/icentia11k/p00060_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00060_s00/results/evaluation_summary.json) |
| `p00075_s00` | Sustained AF/AFL (5,053 beats) | 1 | **97.33%** | **Af F1 98.6%** | [HET](examples/icentia11k/p00075_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00075_s00/results/evaluation_summary.json) |
| `p00026_s00` | Stable Sinus Rhythm | 1 | **100.00%** | N 100.0% | [HET](examples/icentia11k/p00026_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00026_s00/results/evaluation_summary.json) |
| `p00013_s00` | Stable Sinus Rhythm | 1 | **99.92%** | N 100.0% | [HET](examples/icentia11k/p00013_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00013_s00/results/evaluation_summary.json) |
| `p00016_s00` | Sinus + Rare PVCs | 1 | **99.87%** | N 100.0% | [HET](examples/icentia11k/p00016_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00016_s00/results/evaluation_summary.json) |
| `p00207_s00` | Sinus + Rare Ectopy | 1 | **99.19%** | N 99.6% | [HET](examples/icentia11k/p00207_s00/results/het_rr_trend.png) · [Metrics](examples/icentia11k/p00207_s00/results/evaluation_summary.json) |

#### LTAFDB (2-Lead, 128 Hz, 20–26 h — Mean Acc 97.15%)

| Record | Clinical Profile | Leaves | Accuracy | Key Class F1 | Artifacts |
| --- | --- | :---: | :---: | --- | --- |
| `ltafdb_12` | Sustained AF/AFL (24.1 h) | 1 | **99.65%** | **Af F1 99.8%** (`U = 0`) | [HET](examples/ltafdb/ltafdb_12/results/het_rr_trend.png) · [Metrics](examples/ltafdb/ltafdb_12/results/evaluation_summary.json) |
| `ltafdb_08` | Multi-Phase Sinus + Ectopy (25.8 h) | 11 | **98.53%** | **N F1 99.5%** | [HET](examples/ltafdb/ltafdb_08/results/het_rr_trend.png) · [Metrics](examples/ltafdb/ltafdb_08/results/evaluation_summary.json) |
| `ltafdb_00` | Paroxysmal AF + Sinus + PVCs (21.0 h) | 7 | **98.15%** | **N F1 99.3% · Af F1 95.3%** | [HET](examples/ltafdb/ltafdb_00/results/het_rr_trend.png) · [Metrics](examples/ltafdb/ltafdb_00/results/evaluation_summary.json) |
| `ltafdb_06` | Paroxysmal AF + PACs + Sinus (25.3 h) | 5 | **95.20%** | **N F1 97.4% · Af F1 93.7%** | [HET](examples/ltafdb/ltafdb_06/results/het_rr_trend.png) · [Metrics](examples/ltafdb/ltafdb_06/results/evaluation_summary.json) |
| `ltafdb_13` | Paroxysmal AF + PVCs + Sinus (19.9 h) | 4 | **94.23%** | **N 96.1% · V 88.0% · Af 90.9%** | [HET](examples/ltafdb/ltafdb_13/results/het_rr_trend.png) · [Metrics](examples/ltafdb/ltafdb_13/results/evaluation_summary.json) |

</details>

---

## 🧪 Ablation Studies (Table 4)

Reproduce the three architectural ablations from Table 4 with single flags:

| Flag | Ablation Variant | Behavior |
| --- | --- | --- |
| `--no-ate` | w/o Adaptive Temporal Exploration | Fixed recursive bisection (≤ 5 min leaves), bypassing adaptive exploration and consolidation |
| `--no-tcp` | w/o Temporal Context Propagation | Removes parent hypotheses, preceding summaries, and planned sibling context during ATE |
| `--no-bea` | w/o Bottom-Up Evidence Aggregation | Direct root-level flat statistics (`aggregation_mode = "flat_no_bea"`), skipping hierarchical LLM reconciliation |

```bash
python run_holter_reader.py --recording recording.edf --out out/no_ate --no-ate
python run_holter_reader.py --recording recording.edf --out out/no_tcp --no-tcp
python run_holter_reader.py --recording recording.edf --out out/no_bea --no-bea
```

---

## ✅ Offline Evaluation & Tests

Live inference requires **no reference labels**. For offline benchmarking, supply a CSV containing `Beat Symbol` and `Time` or `Time Offset(ms)`:

```bash
# Evaluate beat-level predictions against reference annotations (80 ms matching)
python -m holter_reader.evaluation.evaluate_case out/case_01/leaf_resolution examples/Case_01/annotations.csv

# Run the complete offline unit test suite (220 tests, no API key required)
python -m pytest tests -q
```

---

## 📂 Repository Structure

```text
HolterReader/
├── run_holter_reader.py          # Unified end-to-end CLI entrypoint
├── run_{preprocess,ate,leaf_resolution,aggregation,report}.py
├── holter_reader/
│   ├── preprocessing/            # 1/2/3-lead EDF & WFDB readers, R-peak & SQI
│   ├── workspace/                # Data Repository R and HET tree memory T
│   ├── tools/                    # Regional tools, event stats, FeatureDB delineator
│   ├── exploration/              # Top-down ATE controller & HET plotting (EN/ZH)
│   ├── leaf_resolution/          # Adaptive leaf resolver, AF resolver & origin rules
│   ├── aggregation/              # Bottom-up BEA reconciliation
│   ├── reporting/                # Evidence grounding, HTML & vector PDF export (EN/ZH)
│   └── evaluation/               # Beat-level & case-level offline evaluator
├── examples/                     # 18 de-identified / public ready-to-run showcase cases
│   ├── Case_01..03/              # 3-lead 24h clinical Holter EDFs + EN/ZH reports
│   ├── icentia11k/               # 10 single-lead Icentia11k WFDB records
│   └── ltafdb/                   # 5 two-lead 24h LTAFDB WFDB records
└── tests/                        # 220 offline unit tests
```

---

## 📝 Citation

If you find HolterReader useful in your research, please consider citing our work:

```bibtex
@article{qiu2027holterreader,
  title={HolterReader: Agentic Long-Horizon Evidence Reasoning for Automated Holter ECG Analysis},
  author={Qiu, Jiafeng and Fan, Zhihui and Yan, Siyuan and Shen, Gang},
  year={2027},
  url={https://github.com/hustselab511/HolterReader}
}
```

---

## 🙏 Acknowledgements & Clinical Notice

- **ECG Delineation**: The five modules under `holter_reader/tools/delineator/` are adapted from FeatureDB's ECG feature extraction implementation (Hong et al., [ENCASE](https://doi.org/10.22489/CinC.2017.178-245); [Combining deep neural networks and engineered features](https://doi.org/10.1088/1361-6579/ab15a2)).
- **Public Benchmarks**: Public showcase recordings are sourced from PhysioNet [Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) and [Long Term AF Database (LTAFDB)](https://physionet.org/content/ltafdb/1.0.0/).

> [!IMPORTANT]
> **Clinical Disclaimer**: HolterReader is intended for research and clinical decision support. All clinical recordings in `examples/` are fully de-identified. Always use de-identified inputs with an approved endpoint for live inference; generated reports require review by qualified clinicians.
