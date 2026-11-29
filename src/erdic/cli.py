import argparse
import json
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import sql
from sqlalchemy import Engine, create_engine, text

from erdic.core.config import Settings, get_settings, postgres_url
from erdic.db.session import check_database, engine_for
from erdic.repositories.search import migration_revision


def migration_config() -> Config:
    config = Config(str(Path.cwd() / "alembic.ini"))
    if not config.config_file_name or not Path(config.config_file_name).is_file():
        raise SystemExit("run this command from the ERDIC checkout (alembic.ini missing)")
    return config


def migrate(engine: Engine) -> None:
    with engine.begin() as conn:
        # Only one worker can apply revisions when multiple services start together.
        conn.execute(text("SELECT pg_advisory_xact_lock(768113735)"))
        config = migration_config()
        config.attributes["connection"] = conn
        command.upgrade(config, "head")


def setup_databases(settings: Settings) -> None:
    admin = create_engine(postgres_url(settings.db_admin_url.get_secret_value()), isolation_level="AUTOCOMMIT")
    try:
        for value in (settings.database_url, settings.test_database_url):
            app = postgres_url(value.get_secret_value())
            if not app.database or not app.username:
                raise SystemExit("database URLs must include database and username")
            with admin.connect() as conn:
                driver = conn.connection.driver_connection
                if not conn.scalar(text("SELECT 1 FROM pg_roles WHERE rolname=:name"), {"name": app.username}):
                    driver.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                        sql.Identifier(app.username), sql.Literal(app.password or "")))
                exists = conn.scalar(text("SELECT 1 FROM pg_database WHERE datname=:name"), {"name": app.database})
                if not exists:
                    driver.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(
                        sql.Identifier(app.database), sql.Identifier(app.username)))
            installer = create_engine(admin.url.set(database=app.database), isolation_level="AUTOCOMMIT")
            try:
                with installer.connect() as conn:
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            finally:
                installer.dispose()
    finally:
        admin.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="erdic")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    for name in ("config", "initdb", "dbcheck", "db-setup"):
        sub.add_parser(name)
    args = parser.parse_args()
    settings = get_settings()
    if args.command == "config":
        print(settings.model_dump_json(indent=2, exclude={"llm_base_url", "mlflow_tracking_uri"}))
    elif args.command == "serve":
        uvicorn.run("erdic.main:app", host=args.host, port=args.port)
    elif args.command == "db-setup":
        setup_databases(settings)
    else:
        engine = engine_for(settings.database_url.get_secret_value())
        if args.command == "initdb":
            migrate(engine)
        else:
            checks = check_database(engine)
            with engine.connect() as conn:
                current = migration_revision(conn)
            head = ScriptDirectory.from_config(migration_config()).get_current_head()
            print(json.dumps({**checks, "revision": current, "head": head}))
            if current != head:
                raise SystemExit("schema is not current; run make migrate")


if __name__ == "__main__":
    main()
