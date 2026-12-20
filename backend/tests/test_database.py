import unittest

from app.database import normalize_database_url


class DatabaseUrlTests(unittest.TestCase):
    def test_postgresql_url_uses_installed_psycopg_driver(self):
        url = normalize_database_url(
            "postgresql://postgres.example:secret@db.example.supabase.co:5432/postgres"
        )

        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.host, "db.example.supabase.co")

    def test_explicit_driver_is_preserved(self):
        url = normalize_database_url(
            "postgresql+psycopg://postgres.example:secret@pooler.example:6543/postgres"
        )

        self.assertEqual(url.drivername, "postgresql+psycopg")
