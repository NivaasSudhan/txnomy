# Generated migration to ensure pgvector extension exists
from django.db import migrations
from django.db import connection


def create_pgvector_extension(apps, schema_editor):
    """Create pgvector extension if it doesn't exist."""
    with connection.cursor() as cursor:
        # Check if extension exists
        cursor.execute("""
            SELECT EXISTS(
                SELECT 1 FROM pg_extension WHERE extname = 'vector'
            );
        """)
        exists = cursor.fetchone()[0]
        
        if not exists:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            print("✅ Created pgvector extension")
        else:
            print("✅ pgvector extension already exists")


def reverse_create_pgvector_extension(apps, schema_editor):
    """Drop pgvector extension (optional, for rollback)."""
    with connection.cursor() as cursor:
        cursor.execute("DROP EXTENSION IF EXISTS vector CASCADE;")
        print("⚠️ Dropped pgvector extension")


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0004_add_confidence_statistics'),
    ]

    operations = [
        migrations.RunPython(
            create_pgvector_extension,
            reverse_create_pgvector_extension
        ),
    ]

