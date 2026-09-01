"""
FraudSynth — CLI Generation Script
====================================
Generate synthetic data from any CSV file via command line.

Usage:
    python scripts/generate.py --input data/uploads/demo_fraud_transactions.csv --samples 200
    python scripts/generate.py --input mydata.csv --samples 500 --engine ctgan --output out.csv
"""
import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import pandas as pd
import numpy as np
from datetime import datetime


def load_data(input_path: Path) -> pd.DataFrame:
    ext = input_path.suffix.lower()
    if ext == '.csv':
        return pd.read_csv(input_path)
    elif ext in ('.xlsx', '.xls'):
        return pd.read_excel(input_path)
    elif ext == '.json':
        return pd.read_json(input_path)
    else:
        raise ValueError(f"Unsupported format: {ext}. Use CSV, Excel, or JSON.")


def generate_sdv(source_df: pd.DataFrame, num_samples: int, method: str):
    """Generate with SDV — supports gaussian and ctgan."""
    try:
        try:
            from sdv.metadata import Metadata
            metadata = Metadata.detect_from_dataframe(source_df)
        except (ImportError, AttributeError):
            from sdv.metadata import SingleTableMetadata
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(source_df)

        if method == 'ctgan':
            from sdv.single_table import CTGANSynthesizer
            print(f"  Fitting CTGAN (epochs=100) on {len(source_df)} rows…")
            synth = CTGANSynthesizer(metadata, epochs=100, verbose=False)
            label = 'SDV CTGAN'
        else:
            from sdv.single_table import GaussianCopulaSynthesizer
            print(f"  Fitting GaussianCopula on {len(source_df)} rows…")
            synth = GaussianCopulaSynthesizer(metadata)
            label = 'SDV GaussianCopula'

        synth.fit(source_df)
        print(f"  Sampling {num_samples} records…")
        result = synth.sample(num_rows=num_samples)
        return result, label

    except ImportError:
        return None, None
    except Exception as e:
        print(f"  SDV error: {e}")
        return None, None


def generate_statistical(source_df: pd.DataFrame, num_samples: int):
    """Statistical sampling fallback."""
    try:
        from engine_a.row_completion import SimpleImputationCompletion
        eng = SimpleImputationCompletion()
        eng.train(source_df)
        result = eng.complete_row({}, num_samples=num_samples)
        return result, 'Statistical Sampling'
    except Exception:
        pass

    # Pure numpy fallback
    numeric_cols = source_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in source_df.columns if c not in numeric_cols]
    rows = []
    for _ in range(num_samples):
        base = source_df.sample(1).iloc[0].to_dict()
        row = {}
        for col in numeric_cols:
            std = source_df[col].std()
            row[col] = float(np.clip(
                base[col] + np.random.normal(0, std * 0.1),
                source_df[col].min(), source_df[col].max()
            ))
        for col in cat_cols:
            row[col] = str(np.random.choice(source_df[col].dropna().values))
        rows.append(row)
    return pd.DataFrame(rows), 'Statistical Sampling'


def compute_quality_score(source_df: pd.DataFrame, synth_df: pd.DataFrame) -> float:
    """Quick quality score: mean KS similarity across numeric columns."""
    try:
        from scipy.stats import ks_2samp
        numeric_cols = [c for c in source_df.columns
                        if c in synth_df.columns
                        and pd.api.types.is_numeric_dtype(source_df[c])]
        if not numeric_cols:
            return 0.0
        scores = []
        for col in numeric_cols:
            ks, _ = ks_2samp(source_df[col].dropna(), synth_df[col].dropna())
            scores.append((1 - ks) * 100)
        return round(float(np.mean(scores)), 1)
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser(
        description='FraudSynth — Generate synthetic data from any CSV/Excel/JSON file'
    )
    parser.add_argument('--input',   type=Path, required=True,
                        help='Input data file (CSV, Excel, or JSON)')
    parser.add_argument('--samples', type=int, default=200,
                        help='Number of synthetic records to generate (default: 200)')
    parser.add_argument('--engine',  type=str, default='auto',
                        choices=['auto', 'gaussian', 'ctgan', 'statistical'],
                        help='Generation engine (default: auto)')
    parser.add_argument('--output',  type=Path, default=None,
                        help='Output CSV path (default: data/synthetic/synth_<timestamp>.csv)')
    parser.add_argument('--fraud-only', action='store_true',
                        help='If dataset has fraud_bool column, use only fraud records')
    args = parser.parse_args()

    print()
    print("=" * 60)
    print("  FraudSynth — Synthetic Data Generator")
    print("=" * 60)

    # Load input
    if not args.input.exists():
        print(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)

    print(f"\n[1/4] Loading: {args.input.name}")
    df = load_data(args.input)
    print(f"       Loaded {len(df):,} rows × {len(df.columns)} columns")

    # Optionally filter fraud-only
    source = df.copy()
    if args.fraud_only and 'fraud_bool' in df.columns:
        source = df[df['fraud_bool'] == 1].drop(columns=['fraud_bool'])
        print(f"       Using fraud-only subset: {len(source):,} rows")
    elif 'fraud_bool' in df.columns:
        source = df.drop(columns=['fraud_bool'])

    # Handle missing values
    for col in source.columns:
        if pd.api.types.is_numeric_dtype(source[col]):
            source[col].fillna(source[col].mean(), inplace=True)
        else:
            mode = source[col].mode()
            source[col].fillna(mode[0] if len(mode) else 'Unknown', inplace=True)
            source[col] = source[col].astype(str)

    # Generate
    print(f"\n[2/4] Generating {args.samples:,} synthetic records (engine={args.engine})…")
    synthetic = None
    engine_label = None

    if args.engine in ('auto', 'gaussian'):
        synthetic, engine_label = generate_sdv(source, args.samples, 'gaussian')

    if synthetic is None and args.engine in ('auto', 'ctgan'):
        synthetic, engine_label = generate_sdv(source, args.samples, 'ctgan')

    if synthetic is None or args.engine == 'statistical':
        synthetic, engine_label = generate_statistical(source, args.samples)

    if synthetic is None:
        print("[ERROR] All engines failed.")
        sys.exit(1)

    print(f"       Engine used: {engine_label}")
    print(f"       Generated:   {len(synthetic):,} rows × {len(synthetic.columns)} columns")

    # Quality score
    print(f"\n[3/4] Computing quality metrics…")
    quality = compute_quality_score(source, synthetic)
    print(f"       Quality score (KS similarity): {quality}%")

    # Save
    print(f"\n[4/4] Saving output…")
    if args.output:
        out_path = args.output
    else:
        Path('data/synthetic').mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = Path('data/synthetic') / f'synth_{ts}.csv'

    out_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(out_path, index=False)
    print(f"       Saved to: {out_path}")

    print()
    print("=" * 60)
    print(f"  Done!  {len(synthetic):,} records  |  Quality: {quality}%  |  {engine_label}")
    print("=" * 60)
    print()


if __name__ == '__main__':
    main()
