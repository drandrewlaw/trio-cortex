"""Create cortex schema"""

from yoyo import step

steps = [
    step(
        "CREATE SCHEMA IF NOT EXISTS cortex",
        "DROP SCHEMA IF EXISTS cortex CASCADE"
    )
]
