"""
Django management command to clear all batch runs.
Useful for demo preparation.
"""
from django.core.management.base import BaseCommand
from api.models import Batch


class Command(BaseCommand):
    help = 'Clear all batch runs from the database'

    def add_arguments(self, parser):
        parser.add_argument(
            '--confirm',
            action='store_true',
            help='Skip confirmation prompt',
        )

    def handle(self, *args, **options):
        count = Batch.objects.count()
        
        if count == 0:
            self.stdout.write(self.style.SUCCESS('No batches to delete.'))
            return
        
        if not options['confirm']:
            self.stdout.write(
                self.style.WARNING(
                    f'This will delete {count} batch(es). '
                    'This action cannot be undone.'
                )
            )
            confirm = input('Are you sure? Type "yes" to continue: ')
            if confirm.lower() != 'yes':
                self.stdout.write(self.style.ERROR('Operation cancelled.'))
                return
        
        Batch.objects.all().delete()
        self.stdout.write(
            self.style.SUCCESS(f'Successfully deleted {count} batch(es).')
        )

