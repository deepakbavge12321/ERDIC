"""Require the pgvector extension."""

from alembic import op

revision = "0001_pgvector"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
                BEGIN
                    CREATE EXTENSION vector;
                EXCEPTION WHEN insufficient_privilege THEN
                    RAISE EXCEPTION 'pgvector missing: run make db-setup as a PostgreSQL administrator';
                END;
            END IF;
        END $$;
    """)


def downgrade() -> None:
    # Administrators own the extension, which can be shared with other schemas.
    pass
