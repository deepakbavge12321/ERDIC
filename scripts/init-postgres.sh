#!/bin/sh
set -eu
psql --username "$POSTGRES_USER" --dbname postgres -v ON_ERROR_STOP=1 \
    -v app_password="$ERDIC_DB_PASSWORD" <<'SQL'
CREATE ROLE erdic LOGIN PASSWORD :'app_password';
CREATE DATABASE erdic OWNER erdic;
CREATE DATABASE erdic_test OWNER erdic;
\connect erdic
CREATE EXTENSION vector;
\connect erdic_test
CREATE EXTENSION vector;
SQL
