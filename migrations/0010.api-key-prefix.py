"""Add key_prefix column to api_keys for bcrypt-based lookup.

Legacy SHA-256 rows keep key_prefix NULL until rotated.
New keys store an 8-char prefix for indexed lookup + a bcrypt key_hash.
"""

from yoyo import step

steps = [
    step(
        """
        ALTER TABLE api_keys
            ADD COLUMN IF NOT EXISTS key_prefix VARCHAR(8);
        CREATE INDEX IF NOT EXISTS idx_api_keys_key_prefix
            ON api_keys (key_prefix)
            WHERE key_prefix IS NOT NULL;
        """,
        """
        DROP INDEX IF EXISTS idx_api_keys_key_prefix;
        ALTER TABLE api_keys DROP COLUMN IF EXISTS key_prefix;
        """,
    ),
]
