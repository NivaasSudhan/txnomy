"""
Django management command to clear learned merchant data.
Useful for demo preparation to show the full learning flow.
"""
from django.core.management.base import BaseCommand
from django.core.cache import cache
from api.models import MerchantProfile, MerchantCategory, Feedback


class Command(BaseCommand):
    help = 'Clear learned merchant data (MerchantProfile, MerchantCategory, Feedback) for demo'

    def add_arguments(self, parser):
        parser.add_argument(
            '--merchant',
            type=str,
            help='Clear data for specific merchant identifier (e.g., 987654@paytm)',
        )
        parser.add_argument(
            '--all',
            action='store_true',
            help='Clear ALL learned data (use with caution!)',
        )
        parser.add_argument(
            '--confirm',
            action='store_true',
            help='Skip confirmation prompt',
        )

    def handle(self, *args, **options):
        merchant_id = options.get('merchant')
        clear_all = options.get('all')
        
        if merchant_id:
            # Clear specific merchant
            mp_count = MerchantProfile.objects.filter(normalized_name=merchant_id).count()
            mc_count = MerchantCategory.objects.filter(merchant_identifier=merchant_id).count()
            fb_count = Feedback.objects.filter(upi_id=merchant_id).count()
            
            if mp_count == 0 and mc_count == 0 and fb_count == 0:
                self.stdout.write(self.style.SUCCESS(f'No learned data found for {merchant_id}.'))
                return
            
            if not options['confirm']:
                self.stdout.write(
                    self.style.WARNING(
                        f'This will delete learned data for {merchant_id}:\n'
                        f'  - {mp_count} MerchantProfile(s)\n'
                        f'  - {mc_count} MerchantCategory(s)\n'
                        f'  - {fb_count} Feedback(s)'
                    )
                )
                confirm = input('Are you sure? Type "yes" to continue: ')
                if confirm.lower() != 'yes':
                    self.stdout.write(self.style.ERROR('Operation cancelled.'))
                    return
            
            MerchantProfile.objects.filter(normalized_name=merchant_id).delete()
            MerchantCategory.objects.filter(merchant_identifier=merchant_id).delete()
            Feedback.objects.filter(upi_id=merchant_id).delete()
            
            # Clear cache for this merchant
            cache_key = f"merchant_category:{merchant_id.lower()}"
            cache.delete(cache_key)
            
            self.stdout.write(
                self.style.SUCCESS(
                    f'Successfully deleted learned data for {merchant_id}:\n'
                    f'  - {mp_count} MerchantProfile(s)\n'
                    f'  - {mc_count} MerchantCategory(s)\n'
                    f'  - {fb_count} Feedback(s)'
                )
            )
        
        elif clear_all:
            # Clear ALL learned data
            mp_count = MerchantProfile.objects.count()
            mc_count = MerchantCategory.objects.count()
            fb_count = Feedback.objects.count()
            
            if mp_count == 0 and mc_count == 0 and fb_count == 0:
                self.stdout.write(self.style.SUCCESS('No learned data to delete.'))
                return
            
            if not options['confirm']:
                self.stdout.write(
                    self.style.WARNING(
                        f'This will delete ALL learned data:\n'
                        f'  - {mp_count} MerchantProfile(s)\n'
                        f'  - {mc_count} MerchantCategory(s)\n'
                        f'  - {fb_count} Feedback(s)\n'
                        f'\nThis action cannot be undone!'
                    )
                )
                confirm = input('Are you sure? Type "DELETE ALL" to continue: ')
                if confirm != 'DELETE ALL':
                    self.stdout.write(self.style.ERROR('Operation cancelled.'))
                    return
            
            MerchantProfile.objects.all().delete()
            MerchantCategory.objects.all().delete()
            Feedback.objects.all().delete()
            
            # Clear entire cache
            cache.clear()
            
            self.stdout.write(
                self.style.SUCCESS(
                    f'Successfully deleted ALL learned data:\n'
                    f'  - {mp_count} MerchantProfile(s)\n'
                    f'  - {mc_count} MerchantCategory(s)\n'
                    f'  - {fb_count} Feedback(s)'
                )
            )
        
        else:
            self.stdout.write(
                self.style.ERROR(
                    'Please specify --merchant <merchant_id> or --all.\n'
                    'Example: python manage.py clear_learned_data --merchant 987654@paytm'
                )
            )

