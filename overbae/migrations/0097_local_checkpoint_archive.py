import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("overbae", "0096_billing_budget")]

    operations = [
        migrations.CreateModel(
            name="LocalCheckpointArchive",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True, primary_key=True, serialize=False, verbose_name="ID"
                    ),
                ),
                ("sha256", models.CharField(max_length=64)),
                ("recipe_fingerprint", models.CharField(max_length=64)),
                ("size_bytes", models.PositiveBigIntegerField(null=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                (
                    "job",
                    models.OneToOneField(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="local_checkpoint_archive",
                        to="overbae.finetuningjob",
                    ),
                ),
            ],
        ),
    ]
