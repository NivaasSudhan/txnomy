#!/usr/bin/env python3
"""
Track accuracy improvements over time.
Compares current metrics with historical data and generates trend reports.
"""
import json
import os
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def load_history(filepath='out/ml_accuracy_history.json'):
    """Load accuracy history."""
    if not os.path.exists(filepath):
        return []
    
    with open(filepath, 'r') as f:
        return json.load(f)

def analyze_trends(history):
    """Analyze accuracy trends over time."""
    if len(history) < 2:
        return None
    
    # Sort by timestamp
    history_sorted = sorted(history, key=lambda x: x.get('timestamp', ''))
    
    # Get first and last entries
    first = history_sorted[0]
    last = history_sorted[-1]
    
    trends = {
        'overall_accuracy': {
            'first': first.get('overall_accuracy', 0),
            'last': last.get('overall_accuracy', 0),
            'change': last.get('overall_accuracy', 0) - first.get('overall_accuracy', 0),
            'change_pct': ((last.get('overall_accuracy', 0) - first.get('overall_accuracy', 0)) / first.get('overall_accuracy', 1) * 100) if first.get('overall_accuracy', 0) > 0 else 0
        },
        'ml_pipeline_accuracy': {
            'first': first.get('ml_pipeline_accuracy', 0),
            'last': last.get('ml_pipeline_accuracy', 0),
            'change': last.get('ml_pipeline_accuracy', 0) - first.get('ml_pipeline_accuracy', 0),
            'change_pct': ((last.get('ml_pipeline_accuracy', 0) - first.get('ml_pipeline_accuracy', 0)) / first.get('ml_pipeline_accuracy', 1) * 100) if first.get('ml_pipeline_accuracy', 0) > 0 else 0
        },
        'ml_pipeline_coverage': {
            'first': first.get('ml_pipeline_coverage', 0),
            'last': last.get('ml_pipeline_coverage', 0),
            'change': last.get('ml_pipeline_coverage', 0) - first.get('ml_pipeline_coverage', 0),
        },
        'num_data_points': len(history),
        'time_span': {
            'first': first.get('timestamp', ''),
            'last': last.get('timestamp', '')
        }
    }
    
    return trends

def print_trend_report(trends, history):
    """Print trend analysis report."""
    if not trends:
        print("⚠️  Not enough data points for trend analysis (need at least 2)")
        return
    
    print("=" * 80)
    print("ACCURACY TREND ANALYSIS")
    print("=" * 80)
    
    print(f"\nData Points: {trends['num_data_points']}")
    print(f"Time Span: {trends['time_span']['first']} to {trends['time_span']['last']}")
    
    print("\n📈 Overall Accuracy Trend:")
    print("-" * 80)
    print(f"  First:  {trends['overall_accuracy']['first']*100:.1f}%")
    print(f"  Last:   {trends['overall_accuracy']['last']*100:.1f}%")
    change = trends['overall_accuracy']['change']
    change_pct = trends['overall_accuracy']['change_pct']
    if change > 0:
        print(f"  Change: +{change*100:.1f}% (+{change_pct:.1f}% relative)")
        print(f"  ✓ Improving")
    elif change < 0:
        print(f"  Change: {change*100:.1f}% ({change_pct:.1f}% relative)")
        print(f"  ⚠️  Declining")
    else:
        print(f"  Change: 0.0%")
        print(f"  → Stable")
    
    print("\n🤖 ML Pipeline Accuracy Trend:")
    print("-" * 80)
    print(f"  First:  {trends['ml_pipeline_accuracy']['first']*100:.1f}%")
    print(f"  Last:   {trends['ml_pipeline_accuracy']['last']*100:.1f}%")
    change = trends['ml_pipeline_accuracy']['change']
    change_pct = trends['ml_pipeline_accuracy']['change_pct']
    if change > 0:
        print(f"  Change: +{change*100:.1f}% (+{change_pct:.1f}% relative)")
        print(f"  ✓ Improving")
    elif change < 0:
        print(f"  Change: {change*100:.1f}% ({change_pct:.1f}% relative)")
        print(f"  ⚠️  Declining")
    else:
        print(f"  Change: 0.0%")
        print(f"  → Stable")
    
    print("\n📊 ML Pipeline Coverage Trend:")
    print("-" * 80)
    print(f"  First:  {trends['ml_pipeline_coverage']['first']*100:.1f}%")
    print(f"  Last:   {trends['ml_pipeline_coverage']['last']*100:.1f}%")
    change = trends['ml_pipeline_coverage']['change']
    if change > 0:
        print(f"  Change: +{change*100:.1f}%")
        print(f"  ⚠️  More transactions going through ML (may indicate fast-path issues)")
    elif change < 0:
        print(f"  Change: {change*100:.1f}%")
        print(f"  ✓ More transactions using fast paths")
    else:
        print(f"  Change: 0.0%")
        print(f"  → Stable")
    
    # Recent trend (last 3 data points)
    if len(history) >= 3:
        recent = history[-3:]
        recent_ml = [h.get('ml_pipeline_accuracy', 0) for h in recent]
        if len(recent_ml) == 3:
            recent_trend = 'improving' if recent_ml[-1] > recent_ml[0] else 'declining' if recent_ml[-1] < recent_ml[0] else 'stable'
            print(f"\n📉 Recent Trend (last 3 runs): {recent_trend}")
            print(f"  Values: {[f'{v*100:.1f}%' for v in recent_ml]}")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    history = load_history()
    
    if not history:
        print("⚠️  No accuracy history found.")
        print("   Run 'python scripts/monitor_ml_accuracy.py' first to generate history.")
        sys.exit(1)
    
    trends = analyze_trends(history)
    print_trend_report(trends, history)
    
    # Save trend report
    if trends:
        report_path = Path('out') / 'accuracy_trends.json'
        report_path.parent.mkdir(exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(trends, f, indent=2)
        print(f"\n✓ Trend report saved to: {report_path}")


