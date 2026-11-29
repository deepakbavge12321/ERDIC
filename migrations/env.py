from alembic import context
from pgvector.sqlalchemy import Vector
from sqlalchemy import text

from erdic.core.config import get_settings, postgres_url
from erdic.db.models import Base
from erdic.db.session import engine_for

target_metadata = Base.metadata
VERSION_TABLE = "alembic_version"


def render_item(type_, obj, autogen_context):
    if type_ == "type" and isinstance(obj, Vector):
        autogen_context.imports.add("from pgvector.sqlalchemy import Vector")
        return f"Vector(dim={obj.dim})"
    return False


def include_object(obj, name, type_, reflected, compare_to):
    return type_ != "table" or name != VERSION_TABLE


def run_online(connection):
    schema = connection.scalar(text("SELECT current_schema()"))
    context.configure(
        connection=connection, target_metadata=target_metadata, version_table_schema=schema,
        version_table=VERSION_TABLE, render_item=render_item, include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()

if context.is_offline_mode():
    url = postgres_url(get_settings().database_url.get_secret_value())
    context.configure(dialect_name=url.get_backend_name(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    supplied = context.config.attributes.get("connection")
    if supplied is not None:
        run_online(supplied)
    else:
        engine = engine_for(get_settings().database_url.get_secret_value())
        with engine.begin() as connection:
            run_online(connection)
