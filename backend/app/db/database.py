"""
Database configuration.

WHAT YOU NEED FROM YOUR END:
--------------------------------------------------------------
Option A — SQLite (default, zero setup, good for local dev):
    Nothing to do. A file called `astra.db` will be created
    automatically in the project root.

Option B — PostgreSQL (recommended for production):
    1. Install PostgreSQL and create a database:
           createdb astra_db
    2. Set the DATABASE_URL environment variable:
           export DATABASE_URL="postgresql://user:password@localhost:5432/astra_db"
    3. Install the driver:
           pip install psycopg2-binary

Option C — MySQL:
    export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/astra_db"
    pip install pymysql
--------------------------------------------------------------
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

# Read from environment, fall back to local SQLite
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./astra.db")

# SQLite needs check_same_thread=False; other DBs don't need it
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    """FastAPI dependency — yields a DB session and closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Called once at startup to create all tables if they don't exist."""
    from app.db import models  # noqa: F401 — import so models are registered
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables created / verified.")