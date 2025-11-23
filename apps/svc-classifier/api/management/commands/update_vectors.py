"""
Django management command to update VectorDB from Postgres.
Checks thresholds and updates merchant embeddings and exemplars.

Usage:
    python manage.py update_vectors [--merchant-identifier=ID] [--threshold-check]
"""
from django.core.management.base import BaseCommand
from core.vector_manager import VectorUpdateScheduler
from api.models import TransactionCategory, MerchantCategory


class Command(BaseCommand):
    help = 'Update VectorDB embeddings from Postgres (threshold-based)'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--merchant-identifier',
            type=str,
            default=None,
            help='Update specific merchant identifier'
        )
        parser.add_argument(
            '--threshold-check',
            action='store_true',
            help='Find all merchants meeting VECTOR_UPDATE_THRESHOLD and update them'
        )
    
    def handle(self, *args, **options):
        merchant_identifier = options['merchant_identifier']
        threshold_check = options['threshold_check']
        
        self.stdout.write(self.style.SUCCESS('=' * 60))
        self.stdout.write(self.style.SUCCESS('Updating VectorDB from Postgres'))
        self.stdout.write(self.style.SUCCESS('=' * 60))
        
        scheduler = VectorUpdateScheduler()
        config = scheduler._get_config()
        
        updated_count = 0
        exemplar_count = 0
        
        if merchant_identifier:
            # Update specific merchant
            self.stdout.write(f'\n🔄 Updating merchant: {merchant_identifier}')
            
            if scheduler.check_update_threshold(merchant_identifier):
                if scheduler.update_merchant_embedding(merchant_identifier):
                    updated_count += 1
                    self.stdout.write('   ✓ Merchant embedding updated')
                
                exemplars = scheduler.update_description_exemplars(merchant_identifier)
                exemplar_count += exemplars
                if exemplars > 0:
                    self.stdout.write(f'   ✓ Created {exemplars} exemplars')
            else:
                self.stdout.write('   ⚠️  Threshold not reached, skipping update')
        
        elif threshold_check:
            # Find all merchants meeting threshold
            self.stdout.write('\n🔍 Finding merchants meeting threshold...')
            
            # Get unique merchant identifiers from TransactionCategory
            merchant_identifiers = TransactionCategory.objects.values_list(
                'merchant_identifier', flat=True
            ).distinct()
            
            self.stdout.write(f'   Found {merchant_identifiers.count()} unique merchants')
            
            for mid in merchant_identifiers:
                if scheduler.check_update_threshold(mid):
                    self.stdout.write(f'   Updating {mid}...')
                    
                    if scheduler.update_merchant_embedding(mid):
                        updated_count += 1
                    
                    exemplars = scheduler.update_description_exemplars(mid)
                    exemplar_count += exemplars
        
        else:
            self.stdout.write(self.style.ERROR('Please specify --merchant-identifier or --threshold-check'))
            return
        
        self.stdout.write('\n' + '=' * 60)
        self.stdout.write(self.style.SUCCESS('✓ Vector Update Complete!'))
        self.stdout.write('=' * 60)
        self.stdout.write(f'\nStatistics:')
        self.stdout.write(f'  - Merchant embeddings updated: {updated_count}')
        self.stdout.write(f'  - Description exemplars created: {exemplar_count}')


