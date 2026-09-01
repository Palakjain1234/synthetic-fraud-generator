# FraudSynth — Synthetic Data Generator

Enterprise-grade synthetic tabular data generation for fraud detection teams.  
Upload any CSV → choose an engine → get high-fidelity synthetic records in seconds.

---

## Quick Start (one command)

**Windows — double-click `START_APP.bat`**, or run:

```bash
pip install -r requirements.txt
python web_app.py
```

Then open **http://localhost:5000**

Demo login: `demo@fraudsynth.com` / `demo123`  
Demo data file: `data/uploads/demo_fraud_transactions.csv`

---

## Features

| Feature | Detail |
|---|---|
| **Engines** | SDV GaussianCopula, CTGAN, Statistical Sampling, WGAN-GP (Enterprise) |
| **Input formats** | CSV (web app), CSV / Excel / JSON (CLI) |
| **Quality metrics** | Statistical fidelity, KS test, correlation similarity, privacy score |
| **Distribution charts** | Real vs synthetic side-by-side bar charts (Chart.js) |
| **Column analysis** | Per-column type, mean/mode, match %, KS score |
| **History** | Last 10 generations with download links |
| **Authentication** | Session-based (no database needed) |

---

## Web App Demo Flow

1. Open `http://localhost:5000` → sign in
2. Drag and drop `data/uploads/demo_fraud_transactions.csv`
3. Select engine (try **Auto** or **Advanced WGAN-GP**)
4. Move the slider to set number of records (e.g. 500)
5. Click **Generate Synthetic Data**
6. Explore tabs: Data Preview → Quality Metrics → Distribution Charts → Column Analysis
7. Download the CSV

---

## CLI Usage

```bash
# Basic usage — auto engine, 200 records
python scripts/generate.py --input data/uploads/demo_fraud_transactions.csv --samples 200

# CTGAN engine, 500 records, custom output
python scripts/generate.py --input mydata.csv --samples 500 --engine ctgan --output results/synthetic.csv

# Gaussian Copula, fraud-records only subset
python scripts/generate.py --input data/raw/Base.csv --samples 1000 --engine gaussian --fraud-only
```

---

## Architecture

```
FraudSynth
├── Engine A  — Row Completion
│   ├── GReaT (LLM-based, optional)
│   └── Statistical Sampling (fast fallback)
│
├── Engine B  — Population Generation
│   ├── CPAC Autoencoder (subtype-aware latent space)
│   └── Conditional WGAN-GP (GAN generation)
│
└── Quality Control Pipeline
    ├── Realism Filter (classifier-based)
    ├── Novelty Filter (nearest-neighbour distance)
    └── Taxonomy Filter (feature consistency)
```

**Web app default engine:** SDV GaussianCopula → CTGAN → Statistical Sampling (auto-fallback)

---

## Project Structure

```
SYN/
├── web_app.py              ← Main web application (start here)
├── START_APP.bat           ← One-click launcher (Windows)
├── requirements.txt        ← Python dependencies
│
├── src/
│   ├── engine_a/           ← Row completion engines
│   ├── engine_b/           ← CPAC encoder + WGAN-GP
│   ├── quality_control/    ← 3-stage QC pipeline
│   ├── evaluation/         ← Metrics and validators
│   └── utils/              ← Data utilities
│
├── templates/
│   ├── index.html          ← Main dashboard UI
│   └── login.html          ← Login / signup page
│
├── scripts/
│   ├── generate.py         ← CLI generation script
│   └── train.py            ← Model training script
│
└── data/
    ├── uploads/            ← Uploaded files
    ├── synthetic/          ← Generated output files
    └── raw/                ← Source datasets (BAF dataset goes here)
```

---

## Quality Score Explained

| Score | Rating | Meaning |
|---|---|---|
| 90–100% | Excellent | Near-perfect statistical match |
| 80–89%  | Very Good | Strong fidelity, ready for production |
| 70–79%  | Good | Suitable for most use cases |
| 60–69%  | Fair | Acceptable for augmentation tasks |
| < 60%   | Poor | Consider more training data |

**Formula:** `Quality = 70% × Statistical Fidelity + 30% × Distribution Similarity`

---

## License

Research and demo use only.  
BAF dataset usage governed by CC BY-NC-ND 4.0.
