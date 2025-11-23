#!/usr/bin/env python3
"""
Dataset Comparison Script: Kaggle vs TXNomy Datasets

Downloads Kaggle dataset and compares it with current TXNomy datasets.
Documents structural differences, column mappings, data distributions, etc.
"""
import sys
import os
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import kagglehub

# Setup paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def download_kaggle_dataset():
    """Download the Kaggle dataset."""
    print("="*80)
    print("Downloading Kaggle Dataset: apoorvwatsky/bank-transaction-data")
    print("="*80)
    
    try:
        path = kagglehub.dataset_download("apoorvwatsky/bank-transaction-data")
        print(f"✓ Dataset downloaded to: {path}")
        return Path(path)
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\nNote: Make sure you have kagglehub installed:")
        print("  pip install kagglehub")
        print("\nAnd authenticate with Kaggle:")
        print("  kagglehub login")
        return None

def analyze_dataset_structure(df, name):
    """Analyze structure of a dataset."""
    analysis = {
        'name': name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'null_counts': df.isnull().sum().to_dict(),
        'null_percentages': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'sample_rows': df.head(3).to_dict('records'),
    }
    
    # Numeric columns analysis
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        analysis['numeric_stats'] = {}
        for col in numeric_cols:
            if not df[col].isnull().all():
                stats = df[col].describe()
                analysis['numeric_stats'][col] = {
                    'count': int(stats['count']),
                    'mean': float(stats['mean']) if not pd.isna(stats['mean']) else None,
                    'std': float(stats['std']) if not pd.isna(stats['std']) else None,
                    'min': float(stats['min']) if not pd.isna(stats['min']) else None,
                    'max': float(stats['max']) if not pd.isna(stats['max']) else None,
                    'median': float(stats['50%']) if not pd.isna(stats['50%']) else None,
                }
    
    # Categorical columns analysis
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        analysis['categorical_stats'] = {}
        for col in categorical_cols[:15]:  # Limit to first 15
            value_counts = df[col].value_counts()
            analysis['categorical_stats'][col] = {
                'unique_count': int(df[col].nunique()),
                'null_count': int(df[col].isnull().sum()),
                'top_10_values': value_counts.head(10).to_dict(),
            }
    
    return analysis

def compare_datasets(kaggle_df, txnomy_datasets):
    """Compare Kaggle dataset with TXNomy datasets."""
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'kaggle_dataset': analyze_dataset_structure(kaggle_df, 'Kaggle Bank Transaction Data'),
        'txnomy_datasets': {},
        'differences': {},
    }
    
    # Analyze each TXNomy dataset
    for name, df in txnomy_datasets.items():
        comparison['txnomy_datasets'][name] = analyze_dataset_structure(df, name)
    
    # Find common columns
    kaggle_cols = set(kaggle_df.columns)
    all_txnomy_cols = set()
    for df in txnomy_datasets.values():
        all_txnomy_cols.update(df.columns)
    
    common_cols = kaggle_cols & all_txnomy_cols
    kaggle_only = kaggle_cols - all_txnomy_cols
    txnomy_only = all_txnomy_cols - kaggle_cols
    
    comparison['differences']['columns'] = {
        'common': sorted(list(common_cols)),
        'kaggle_only': sorted(list(kaggle_only)),
        'txnomy_only': sorted(list(txnomy_only)),
    }
    
    # Compare data types for common columns
    type_comparison = {}
    for col in common_cols:
        kaggle_type = str(kaggle_df[col].dtype)
        txnomy_types = {}
        for name, df in txnomy_datasets.items():
            if col in df.columns:
                txnomy_types[name] = str(df[col].dtype)
        
        if len(set([kaggle_type] + list(txnomy_types.values()))) > 1:
            type_comparison[col] = {
                'kaggle': kaggle_type,
                'txnomy': txnomy_types,
            }
    
    comparison['differences']['type_mismatches'] = type_comparison
    
    # Compare distributions for common numeric columns
    numeric_comparison = {}
    for col in common_cols:
        if kaggle_df[col].dtype in [np.number]:
            if not kaggle_df[col].isnull().all():
                numeric_comparison[col] = {
                    'kaggle': {
                        'mean': float(kaggle_df[col].mean()) if not kaggle_df[col].isnull().all() else None,
                        'std': float(kaggle_df[col].std()) if not kaggle_df[col].isnull().all() else None,
                        'min': float(kaggle_df[col].min()) if not kaggle_df[col].isnull().all() else None,
                        'max': float(kaggle_df[col].max()) if not kaggle_df[col].isnull().all() else None,
                        'median': float(kaggle_df[col].median()) if not kaggle_df[col].isnull().all() else None,
                    },
                    'txnomy': {},
                }
                
                for name, df in txnomy_datasets.items():
                    if col in df.columns and df[col].dtype in [np.number]:
                        if not df[col].isnull().all():
                            numeric_comparison[col]['txnomy'][name] = {
                                'mean': float(df[col].mean()) if not df[col].isnull().all() else None,
                                'std': float(df[col].std()) if not df[col].isnull().all() else None,
                                'min': float(df[col].min()) if not df[col].isnull().all() else None,
                                'max': float(df[col].max()) if not df[col].isnull().all() else None,
                                'median': float(df[col].median()) if not df[col].isnull().all() else None,
                            }
    
    comparison['differences']['numeric_distributions'] = numeric_comparison
    
    # Compare category distributions if category columns exist
    category_comparison = {}
    category_cols = [col for col in common_cols if 'category' in col.lower() or 'label' in col.lower() or 'type' in col.lower()]
    
    for col in category_cols:
        if col in kaggle_df.columns:
            kaggle_cats = kaggle_df[col].value_counts().to_dict()
            category_comparison[col] = {
                'kaggle': {
                    'unique_count': int(kaggle_df[col].nunique()),
                    'null_count': int(kaggle_df[col].isnull().sum()),
                    'top_10': {str(k): int(v) for k, v in list(kaggle_cats.items())[:10]},
                },
                'txnomy': {},
            }
            
            for name, df in txnomy_datasets.items():
                if col in df.columns:
                    txnomy_cats = df[col].value_counts().to_dict()
                    category_comparison[col]['txnomy'][name] = {
                        'unique_count': int(df[col].nunique()),
                        'null_count': int(df[col].isnull().sum()),
                        'top_10': {str(k): int(v) for k, v in list(txnomy_cats.items())[:10]},
                    }
    
    comparison['differences']['category_distributions'] = category_comparison
    
    return comparison

def load_txnomy_datasets():
    """Load all TXNomy datasets for comparison."""
    datasets = {}
    dataset_paths = {
        'realistic_complete': 'datasets/realistic_txnomy/transactions_complete.csv',
        'realistic_raw': 'datasets/realistic_txnomy/transactions_raw.csv',
        'generated_test': 'datasets/generated/transactions_test.csv',
        'test': 'datasets/transactions_test.csv',
    }
    
    for name, path in dataset_paths.items():
        full_path = project_root / path
        if full_path.exists():
            try:
                df = pd.read_csv(full_path, nrows=10000)  # Limit to 10k rows for analysis
                datasets[name] = df
                print(f"✓ Loaded {name}: {df.shape[0]} rows, {df.shape[1]} columns")
            except Exception as e:
                print(f"⚠️  Could not load {name}: {e}")
        else:
            print(f"⚠️  Dataset not found: {full_path}")
    
    return datasets

def generate_report(comparison, output_dir='out'):
    """Generate a human-readable comparison report."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # JSON report
    json_path = output_path / 'dataset_comparison.json'
    with open(json_path, 'w') as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\n✓ JSON report saved: {json_path}")
    
    # Markdown report
    md_path = output_path / 'dataset_comparison.md'
    with open(md_path, 'w') as f:
        f.write("# Dataset Comparison Report: Kaggle vs TXNomy\n\n")
        f.write(f"**Generated:** {comparison['timestamp']}\n\n")
        
        # Kaggle Dataset Info
        f.write("## Kaggle Dataset\n\n")
        kaggle = comparison['kaggle_dataset']
        f.write(f"- **Rows:** {kaggle['shape'][0]:,}\n")
        f.write(f"- **Columns:** {kaggle['shape'][1]}\n")
        f.write(f"- **Column Names:** {', '.join(kaggle['columns'])}\n\n")
        
        # TXNomy Datasets Info
        f.write("## TXNomy Datasets\n\n")
        for name, data in comparison['txnomy_datasets'].items():
            f.write(f"### {name}\n")
            f.write(f"- **Rows:** {data['shape'][0]:,}\n")
            f.write(f"- **Columns:** {data['shape'][1]}\n")
            f.write(f"- **Column Names:** {', '.join(data['columns'])}\n\n")
        
        # Column Differences
        f.write("## Column Differences\n\n")
        diff = comparison['differences']
        f.write(f"### Common Columns ({len(diff['columns']['common'])})\n")
        f.write(f"{', '.join(diff['columns']['common'])}\n\n")
        
        f.write(f"### Kaggle-Only Columns ({len(diff['columns']['kaggle_only'])})\n")
        for col in diff['columns']['kaggle_only']:
            f.write(f"- `{col}`\n")
        f.write("\n")
        
        f.write(f"### TXNomy-Only Columns ({len(diff['columns']['txnomy_only'])})\n")
        for col in diff['columns']['txnomy_only']:
            f.write(f"- `{col}`\n")
        f.write("\n")
        
        # Type Mismatches
        if diff['type_mismatches']:
            f.write("## Data Type Mismatches\n\n")
            for col, types in diff['type_mismatches'].items():
                f.write(f"### `{col}`\n")
                f.write(f"- **Kaggle:** {types['kaggle']}\n")
                for name, dtype in types['txnomy'].items():
                    f.write(f"- **{name}:** {dtype}\n")
                f.write("\n")
        
        # Numeric Distributions
        if diff['numeric_distributions']:
            f.write("## Numeric Distribution Comparison\n\n")
            for col, stats in diff['numeric_distributions'].items():
                f.write(f"### `{col}`\n\n")
                f.write("| Dataset | Mean | Std | Min | Max | Median |\n")
                f.write("|---------|------|-----|-----|-----|--------|\n")
                k_stats = stats['kaggle']
                f.write(f"| **Kaggle** | {k_stats['mean']:.2f} | {k_stats['std']:.2f} | {k_stats['min']:.2f} | {k_stats['max']:.2f} | {k_stats['median']:.2f} |\n")
                for name, t_stats in stats['txnomy'].items():
                    f.write(f"| {name} | {t_stats['mean']:.2f} | {t_stats['std']:.2f} | {t_stats['min']:.2f} | {t_stats['max']:.2f} | {t_stats['median']:.2f} |\n")
                f.write("\n")
        
        # Category Distributions
        if diff['category_distributions']:
            f.write("## Category Distribution Comparison\n\n")
            for col, cats in diff['category_distributions'].items():
                f.write(f"### `{col}`\n\n")
                f.write(f"**Kaggle:** {cats['kaggle']['unique_count']} unique categories")
                if cats['kaggle']['null_count'] > 0:
                    f.write(f" ({cats['kaggle']['null_count']} null values)")
                f.write("\n\n")
                f.write("Top 10 categories:\n")
                for cat, count in cats['kaggle']['top_10'].items():
                    f.write(f"- `{cat}`: {count}\n")
                f.write("\n")
                
                for name, txnomy_cats in cats['txnomy'].items():
                    f.write(f"**{name}:** {txnomy_cats['unique_count']} unique categories")
                    if txnomy_cats['null_count'] > 0:
                        f.write(f" ({txnomy_cats['null_count']} null values)")
                    f.write("\n\n")
                    f.write("Top 10 categories:\n")
                    for cat, count in txnomy_cats['top_10'].items():
                        f.write(f"- `{cat}`: {count}\n")
                    f.write("\n")
        
        # Sample Data
        f.write("## Sample Data\n\n")
        f.write("### Kaggle Dataset (First 3 Rows)\n\n")
        kaggle_df_sample = pd.DataFrame(kaggle['sample_rows'])
        f.write("```\n")
        f.write(kaggle_df_sample.to_string())
        f.write("\n```\n\n")
        
        # TXNomy sample data
        for name, data in comparison['txnomy_datasets'].items():
            f.write(f"### {name} (First 3 Rows)\n\n")
            txnomy_df_sample = pd.DataFrame(data['sample_rows'])
            f.write("```\n")
            f.write(txnomy_df_sample.to_string())
            f.write("\n```\n\n")
        
        # Recommendations
        f.write("## Recommendations\n\n")
        f.write("### Column Mapping\n\n")
        f.write("Based on the comparison, here are suggested column mappings:\n\n")
        
        common = diff['columns']['common']
        if common:
            f.write("**Direct mappings (same column names):**\n")
            for col in common:
                f.write(f"- `{col}` → `{col}`\n")
            f.write("\n")
        
        f.write("### Data Transformations Needed\n\n")
        f.write("1. **Type conversions:** Check type_mismatches section above\n")
        f.write("2. **Missing value handling:** Review null_percentages in JSON report\n")
        f.write("3. **Category normalization:** Align category names between datasets\n")
        f.write("4. **Feature extraction:** Extract merchant names, UPI IDs from descriptions if needed\n\n")
        
        f.write("### Testing Suitability\n\n")
        f.write("The Kaggle dataset can be used for testing if:\n")
        f.write("- Category columns exist and align with TXNomy taxonomy\n")
        f.write("- Transaction descriptions are in similar format\n")
        f.write("- Required fields (amount, description, etc.) are present\n\n")
    
    print(f"✓ Markdown report saved: {md_path}")
    
    return json_path, md_path

def main():
    """Main comparison workflow."""
    print("\n" + "="*80)
    print("Dataset Comparison: Kaggle vs TXNomy")
    print("="*80 + "\n")
    
    # Download Kaggle dataset
    kaggle_path = download_kaggle_dataset()
    if not kaggle_path:
        print("\n❌ Cannot proceed without Kaggle dataset")
        return
    
    # Find data files in Kaggle dataset (CSV, Excel, etc.)
    data_files = []
    data_files.extend(list(kaggle_path.glob("*.csv")))
    data_files.extend(list(kaggle_path.glob("*.xlsx")))
    data_files.extend(list(kaggle_path.glob("*.xls")))
    
    if not data_files:
        print(f"\n⚠️  No data files found in {kaggle_path}")
        print("Files in directory:")
        for f in kaggle_path.iterdir():
            print(f"  - {f.name}")
        return
    
    print(f"\nFound {len(data_files)} data file(s) in Kaggle dataset:")
    for f in data_files:
        print(f"  - {f.name} ({f.stat().st_size / 1024:.1f} KB)")
    
    # Load Kaggle dataset (use largest file)
    kaggle_file = max(data_files, key=lambda f: f.stat().st_size)
    print(f"\nLoading Kaggle dataset from: {kaggle_file.name}")
    try:
        if kaggle_file.suffix in ['.xlsx', '.xls']:
            # Read Excel file (first sheet)
            kaggle_df = pd.read_excel(kaggle_file, nrows=10000)  # Limit for analysis
        else:
            kaggle_df = pd.read_csv(kaggle_file, nrows=10000)  # Limit for analysis
        print(f"✓ Loaded {len(kaggle_df)} rows, {len(kaggle_df.columns)} columns")
    except Exception as e:
        print(f"❌ Error loading Kaggle dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Load TXNomy datasets
    print("\n" + "-"*80)
    print("Loading TXNomy Datasets")
    print("-"*80)
    txnomy_datasets = load_txnomy_datasets()
    
    if not txnomy_datasets:
        print("\n❌ No TXNomy datasets found")
        return
    
    # Compare datasets
    print("\n" + "-"*80)
    print("Comparing Datasets")
    print("-"*80)
    comparison = compare_datasets(kaggle_df, txnomy_datasets)
    
    # Generate reports
    print("\n" + "-"*80)
    print("Generating Reports")
    print("-"*80)
    json_path, md_path = generate_report(comparison)
    
    print("\n" + "="*80)
    print("Comparison Complete!")
    print("="*80)
    print(f"\nReports saved:")
    print(f"  - {json_path}")
    print(f"  - {md_path}")

if __name__ == '__main__':
    main()

