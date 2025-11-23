"""
Django management command to process pending feedbacks in batch.
Implements trust-weighted consensus and state machine transitions.

Usage:
    python manage.py process_feedback [--batch-size=100] [--immediate-only]
"""
from django.core.management.base import BaseCommand
from core.feedback import FeedbackProcessor


class Command(BaseCommand):
    help = 'Process pending feedbacks with trust-weighted consensus'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--batch-size',
            type=int,
            default=100,
            help='Number of feedbacks to process in one batch (default: 100)'
        )
        parser.add_argument(
            '--immediate-only',
            action='store_true',
            help='Only process high-confidence feedbacks (user_confidence >= 0.90)'
        )
    
    def handle(self, *args, **options):
        batch_size = options['batch_size']
        immediate_only = options['immediate_only']
        
        self.stdout.write(self.style.SUCCESS('=' * 60))
        self.stdout.write(self.style.SUCCESS('Processing Pending Feedbacks'))
        self.stdout.write(self.style.SUCCESS('=' * 60))
        
        processor = FeedbackProcessor()
        
        # Process pending feedbacks
        results = processor.process_pending_feedbacks(
            batch_size=batch_size,
            immediate_only=immediate_only
        )
        
        self.stdout.write(f'\n📊 Processing Results:')
        self.stdout.write(f'   Processed: {results["processed"]}')
        self.stdout.write(f'   Errors: {results["errors"]}')
        self.stdout.write(f'   Consensus Reached: {results["consensus_reached"]}')
        self.stdout.write(f'   Conflicts Resolved: {results["conflicts_resolved"]}')
        
        self.stdout.write('\n' + '=' * 60)
        self.stdout.write(self.style.SUCCESS('✓ Feedback Processing Complete!'))
        self.stdout.write('=' * 60)


