"""
Django management command to recover batches stuck in 'processing' state.

This can happen when:
- Celery worker crashes before completing the batch
- Worker is manually stopped
- System restart during batch processing
"""
from django.core.management.base import BaseCommand
from django.utils import timezone
from datetime import timedelta
from api.models import Batch


class Command(BaseCommand):
    help = 'Recover batches stuck in processing state'

    def add_arguments(self, parser):
        parser.add_argument(
            '--timeout-minutes',
            type=int,
            default=60,
            help='Mark batches as failed if stuck for more than N minutes (default: 60)'
        )
        parser.add_argument(
            '--dry-run',
            action='store_true',
            help='Show what would be recovered without making changes'
        )

    def handle(self, *args, **options):
        timeout_minutes = options['timeout_minutes']
        dry_run = options['dry_run']
        
        # Find batches stuck in processing state
        timeout_threshold = timezone.now() - timedelta(minutes=timeout_minutes)
        
        stuck_batches = Batch.objects.filter(
            status='processing',
            updated_at__lt=timeout_threshold
        )
        
        count = stuck_batches.count()
        
        if count == 0:
            self.stdout.write(self.style.SUCCESS('✅ No stuck batches found'))
            return
        
        self.stdout.write(
            self.style.WARNING(
                f'⚠️  Found {count} batch(es) stuck in processing state:'
            )
        )
        
        for batch in stuck_batches:
            age_minutes = (timezone.now() - batch.updated_at).total_seconds() / 60
            self.stdout.write(
                f'  - Batch {batch.batch_id}: '
                f'{batch.processed_transactions}/{batch.total_transactions} processed, '
                f'stuck for {age_minutes:.1f} minutes'
            )
        
        if dry_run:
            self.stdout.write(
                self.style.WARNING(
                    '\n🔍 DRY RUN: No changes made. Remove --dry-run to recover batches.'
                )
            )
            return
        
        # Recover stuck batches
        recovered = 0
        for batch in stuck_batches:
            batch.status = 'failed'
            if not batch.errors:
                batch.errors = []
            batch.errors.append({
                'error': 'Batch recovery: Stuck in processing state (worker likely crashed)',
                'timestamp': timezone.now().isoformat(),
                'recovered_at': timezone.now().isoformat(),
                'processed_at_stuck': batch.processed_transactions,
                'total_transactions': batch.total_transactions
            })
            batch.save()
            recovered += 1
            self.stdout.write(
                self.style.SUCCESS(f'✅ Recovered batch {batch.batch_id}')
            )
        
        self.stdout.write(
            self.style.SUCCESS(
                f'\n✅ Successfully recovered {recovered} batch(es)'
            )
        )

