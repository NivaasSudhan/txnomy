"""
Django management command for classifier evaluation.
Usage: python manage.py evaluate_classifier
"""

import sys
import os
import pandas as pd  # pyright: ignore[reportMissingImports]
import numpy as np
import json
from datetime import datetime
from collections import defaultdict

# Add libs to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../../libs'))

from django.core.management.base import BaseCommand
from core.services import HybridClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix
)


class Command(BaseCommand):
    help = 'Evaluate TXNomy classifier on test datasets'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--dataset',
            type=str,
            default='synthetic',
            choices=['realistic', 'generated', 'synthetic', 'both'],
            help='Which dataset to evaluate (synthetic = new synthetic dataset)'
        )
        parser.add_argument(
            '--sample-size',
            type=int,
            default=500,
            help='Number of samples to evaluate (for faster testing)'
        )
        parser.add_argument(
            '--output',
            type=str,
            default='evaluation_results.json',
            help='Output file for results'
        )
    
    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('\n' + '='*80))
        self.stdout.write(self.style.SUCCESS('TXNomy Classifier Evaluation'))
        self.stdout.write(self.style.SUCCESS('='*80))
        
        dataset_choice = options['dataset']
        sample_size = options['sample_size']
        output_file = options['output']
        
        # Initialize classifier
        self.stdout.write('Initializing classifier...')
        classifier = HybridClassifier()
        
        results = {}
        
        # Evaluate realistic dataset
        if dataset_choice in ['realistic', 'both']:
            self.stdout.write(self.style.WARNING('\n' + '#'*80))
            self.stdout.write(self.style.WARNING('# Dataset 1: Realistic TXNomy'))
            self.stdout.write(self.style.WARNING('#'*80))
            
            realistic_path = '/Users/nivaassudhan/Desktop/code/Hackathon/txnomy/datasets/realistic_txnomy/transactions_complete.csv'
            
            try:
                result = self.evaluate_dataset(
                    classifier,
                    realistic_path,
                    'realistic_dataset',
                    sample_size
                )
                results['realistic_dataset'] = result
            except Exception as e:
                self.stdout.write(self.style.ERROR(f'Error evaluating realistic dataset: {e}'))
                import traceback
                traceback.print_exc()
        
        # Evaluate generated dataset
        if dataset_choice in ['generated', 'both']:
            self.stdout.write(self.style.WARNING('\n' + '#'*80))
            self.stdout.write(self.style.WARNING('# Dataset 2: Generated Test Set'))
            self.stdout.write(self.style.WARNING('#'*80))
            
            generated_path = '/Users/nivaassudhan/Desktop/code/Hackathon/txnomy/datasets/generated/transactions_test.csv'
            
            try:
                result = self.evaluate_dataset(
                    classifier,
                    generated_path,
                    'generated_dataset',
                    sample_size
                )
                results['generated_dataset'] = result
            except Exception as e:
                self.stdout.write(self.style.ERROR(f'Error evaluating generated dataset: {e}'))
                import traceback
                traceback.print_exc()
        
        # Evaluate synthetic dataset
        if dataset_choice in ['synthetic', 'both']:
            self.stdout.write(self.style.WARNING('\n' + '#'*80))
            self.stdout.write(self.style.WARNING('# Dataset 3: Synthetic Test Set (production-like dataset)'))
            self.stdout.write(self.style.WARNING('#'*80))
            
            synthetic_path = '/Users/nivaassudhan/Desktop/code/Hackathon/txnomy/datasets/transactions_test.csv'
            
            try:
                result = self.evaluate_dataset(
                    classifier,
                    synthetic_path,
                    'synthetic_dataset',
                    sample_size
                )
                results['synthetic_dataset'] = result
            except Exception as e:
                self.stdout.write(self.style.ERROR(f'Error evaluating synthetic dataset: {e}'))
                import traceback
                traceback.print_exc()
        
        # Save results
        self.save_results(results, output_file)
        
        self.stdout.write(self.style.SUCCESS('\n' + '='*80))
        self.stdout.write(self.style.SUCCESS('Evaluation Complete!'))
        self.stdout.write(self.style.SUCCESS('='*80))
    
    def evaluate_dataset(self, classifier, csv_path, dataset_name, sample_size):
        """Evaluate classifier on a dataset."""
        self.stdout.write(f'\nLoading dataset from {csv_path}...')
        
        df = pd.read_csv(csv_path)
        self.stdout.write(f'Loaded {len(df)} transactions')
        
        # Sample if needed
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
            self.stdout.write(f'Using sample of {sample_size} transactions')
        
        # Extract data
        descriptions = df['description'].tolist()
        # Handle both 'category' and 'category_l1' column names
        if 'category_l1' in df.columns:
            ground_truth_l1 = df['category_l1'].tolist()
        elif 'category' in df.columns:
            ground_truth_l1 = df['category'].tolist()
        else:
            raise ValueError(f"Dataset must have either 'category' or 'category_l1' column. Found columns: {list(df.columns)}")
        
        # Extract amounts if available
        amounts = None
        if 'amount' in df.columns:
            amounts = df['amount'].tolist()
        
        # Classify all transactions
        self.stdout.write(f'\nClassifying {len(descriptions)} transactions...')
        predictions = []
        confidences = []
        sources = []
        
        # Collect semantic classifier metrics if available
        semantic_metrics = None
        if hasattr(classifier, 'semantic_classifier'):
            # Reset metrics before evaluation
            classifier.semantic_classifier.reset_metrics()
        
        for i, desc in enumerate(descriptions):
            if (i + 1) % 100 == 0:
                self.stdout.write(f'  Progress: {i+1}/{len(descriptions)} ({(i+1)/len(descriptions)*100:.1f}%)')
            
            try:
                # Pass amount if available
                if amounts is not None:
                    result = classifier.classify(desc, amount=amounts[i])
                else:
                    result = classifier.classify(desc)
                predictions.append(result['category'])
                confidences.append(result['confidence'])
                sources.append(result.get('source', 'unknown'))
            except Exception as e:
                self.stdout.write(self.style.ERROR(f'  Error classifying transaction {i}: {e}'))
                predictions.append('Other')
                confidences.append(0.0)
                sources.append('error')
        
        self.stdout.write(self.style.SUCCESS('Classification complete!'))
        
        # Collect semantic classifier metrics
        if hasattr(classifier, 'semantic_classifier'):
            semantic_metrics = classifier.semantic_classifier.get_metrics()
        
        # Calculate metrics
        metrics = self.calculate_metrics(ground_truth_l1, predictions, confidences)
        
        # Print results
        self.print_metrics(metrics)
        
        # Analyze errors
        error_analysis = self.analyze_errors(
            descriptions, ground_truth_l1, predictions, confidences, sources
        )
        
        # Print semantic classifier metrics if available
        if semantic_metrics:
            self.print_semantic_metrics(semantic_metrics)
        
        return {
            'L1': {
                'metrics': metrics,
                'error_analysis': error_analysis,
                'semantic_metrics': semantic_metrics
            }
        }
    
    def calculate_metrics(self, y_true, y_pred, confidences):
        """Calculate evaluation metrics."""
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Per-category metrics
        categories = sorted(list(set(y_true + y_pred)))
        per_category = {}
        
        for cat in categories:
            cat_true = [1 if t == cat else 0 for t in y_true]
            cat_pred = [1 if p == cat else 0 for p in y_pred]
            
            per_category[cat] = {
                'f1': float(f1_score(cat_true, cat_pred, zero_division=0)),
                'precision': float(precision_score(cat_true, cat_pred, zero_division=0)),
                'recall': float(recall_score(cat_true, cat_pred, zero_division=0)),
                'support': int(sum(cat_true))
            }
        
        # Confidence stats
        correct_mask = [t == p for t, p in zip(y_true, y_pred)]
        avg_conf_correct = np.mean([c for c, correct in zip(confidences, correct_mask) if correct]) if any(correct_mask) else 0.0
        avg_conf_incorrect = np.mean([c for c, correct in zip(confidences, correct_mask) if not correct]) if not all(correct_mask) else 0.0
        
        return {
            'accuracy': float(accuracy),
            'f1_macro': float(f1_macro),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'per_category': per_category,
            'avg_confidence': float(np.mean(confidences)),
            'avg_confidence_correct': float(avg_conf_correct),
            'avg_confidence_incorrect': float(avg_conf_incorrect),
            'total_samples': len(y_true)
        }
    
    def print_metrics(self, metrics):
        """Print metrics to console."""
        self.stdout.write(self.style.SUCCESS('\n' + '='*80))
        self.stdout.write(self.style.SUCCESS('EVALUATION RESULTS'))
        self.stdout.write(self.style.SUCCESS('='*80))
        
        self.stdout.write(f'\nOverall Metrics:')
        self.stdout.write(f'  Accuracy:          {metrics["accuracy"]:.4f}')
        self.stdout.write(f'  F1 Score (macro):  {metrics["f1_macro"]:.4f}')
        self.stdout.write(f'  Precision (macro): {metrics["precision_macro"]:.4f}')
        self.stdout.write(f'  Recall (macro):    {metrics["recall_macro"]:.4f}')
        
        self.stdout.write(f'\nConfidence Statistics:')
        self.stdout.write(f'  Average:           {metrics["avg_confidence"]:.4f}')
        self.stdout.write(f'  Correct:           {metrics["avg_confidence_correct"]:.4f}')
        self.stdout.write(f'  Incorrect:         {metrics["avg_confidence_incorrect"]:.4f}')
        
        self.stdout.write(f'\nPer-Category Performance (sorted by F1):')
        per_cat = sorted(
            metrics['per_category'].items(),
            key=lambda x: x[1]['f1'],
            reverse=True
        )
        
        self.stdout.write(f'  {"Category":<20} {"F1":>8} {"Prec":>8} {"Rec":>8} {"Support":>8}')
        self.stdout.write(f'  {"-"*60}')
        for cat, cat_metrics in per_cat:
            self.stdout.write(
                f'  {cat:<20} {cat_metrics["f1"]:>8.4f} '
                f'{cat_metrics["precision"]:>8.4f} '
                f'{cat_metrics["recall"]:>8.4f} '
                f'{cat_metrics["support"]:>8}'
            )
    
    def analyze_errors(self, descriptions, y_true, y_pred, confidences, sources):
        """Analyze classification errors."""
        errors = []
        for i, (desc, true, pred, conf, src) in enumerate(
            zip(descriptions, y_true, y_pred, confidences, sources)
        ):
            if true != pred:
                errors.append({
                    'description': desc[:100],
                    'ground_truth': true,
                    'predicted': pred,
                    'confidence': float(conf),
                    'source': src
                })
        
        # Group errors by category
        errors_by_category = defaultdict(int)
        for error in errors:
            errors_by_category[error['ground_truth']] += 1
        
        self.stdout.write(f'\nError Analysis:')
        self.stdout.write(f'  Total errors: {len(errors)}')
        self.stdout.write(f'  Error rate: {len(errors)/len(y_true):.2%}')
        
        self.stdout.write(f'\nTop 5 Sample Errors:')
        for error in errors[:5]:
            self.stdout.write(f'  True: {error["ground_truth"]:15} Pred: {error["predicted"]:15} (conf: {error["confidence"]:.2f})')
            self.stdout.write(f'    {error["description"]}')
        
        return {
            'total_errors': len(errors),
            'error_rate': float(len(errors)/len(y_true)),
            'sample_errors': errors[:20],
            'errors_by_category': dict(errors_by_category)
        }
    
    def print_semantic_metrics(self, semantic_metrics):
        """Print semantic classifier metrics."""
        self.stdout.write(self.style.SUCCESS('\n' + '='*80))
        self.stdout.write(self.style.SUCCESS('SEMANTIC CLASSIFIER METRICS'))
        self.stdout.write(self.style.SUCCESS('='*80))
        
        if 'encode_ms' in semantic_metrics:
            encode = semantic_metrics['encode_ms']
            self.stdout.write(f'\nEncoding Time (ms):')
            self.stdout.write(f'  Mean:   {encode["mean"]:.2f}')
            self.stdout.write(f'  P50:    {encode["p50"]:.2f}')
            self.stdout.write(f'  P95:    {encode["p95"]:.2f}')
            self.stdout.write(f'  P99:    {encode["p99"]:.2f}')
            self.stdout.write(f'  Count:  {encode["count"]}')
        
        if 'ann_ms_total' in semantic_metrics:
            ann = semantic_metrics['ann_ms_total']
            self.stdout.write(f'\nANN Search Time (ms):')
            self.stdout.write(f'  Mean:   {ann["mean"]:.2f}')
            self.stdout.write(f'  P50:    {ann["p50"]:.2f}')
            self.stdout.write(f'  P95:    {ann["p95"]:.2f}')
            self.stdout.write(f'  P99:    {ann["p99"]:.2f}')
            self.stdout.write(f'  Count:  {ann["count"]}')
        
        if 'total_ms' in semantic_metrics:
            total = semantic_metrics['total_ms']
            self.stdout.write(f'\nTotal Classification Time (ms):')
            self.stdout.write(f'  Mean:   {total["mean"]:.2f}')
            self.stdout.write(f'  P50:    {total["p50"]:.2f}')
            self.stdout.write(f'  P95:    {total["p95"]:.2f}')
            self.stdout.write(f'  P99:    {total["p99"]:.2f}')
            self.stdout.write(f'  Count:  {total["count"]}')
        
        if 'conf_sem_distribution' in semantic_metrics:
            conf = semantic_metrics['conf_sem_distribution']
            self.stdout.write(f'\nConfidence Distribution:')
            self.stdout.write(f'  Mean:   {conf["mean"]:.4f}')
            self.stdout.write(f'  P50:    {conf["p50"]:.4f}')
            self.stdout.write(f'  P95:    {conf["p95"]:.4f}')
            self.stdout.write(f'  P99:    {conf["p99"]:.4f}')
            self.stdout.write(f'  Std:    {conf["std"]:.4f}')
            self.stdout.write(f'  Count:  {conf["count"]}')
        
        self.stdout.write(f'\nFeature Usage:')
        self.stdout.write(f'  Query Fusion:     {semantic_metrics.get("query_fusion_count", 0)}')
        self.stdout.write(f'  Query Expansion:  {semantic_metrics.get("query_expansion_count", 0)}')
        self.stdout.write(f'  Input Prior:      {semantic_metrics.get("input_prior_count", 0)}')
        
        if 'category_distribution' in semantic_metrics:
            cat_dist = semantic_metrics['category_distribution']
            self.stdout.write(f'\nCategory Distribution:')
            for cat, count in sorted(cat_dist.items(), key=lambda x: x[1], reverse=True)[:10]:
                self.stdout.write(f'  {cat:<20} {count:>5}')
    
    def save_results(self, results, output_file):
        """Save results to JSON."""
        self.stdout.write(f'\nSaving results to {output_file}...')
        
        output_path = f'/Users/nivaassudhan/Desktop/code/Hackathon/txnomy/{output_file}'
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.stdout.write(self.style.SUCCESS(f'Results saved to {output_path}'))

