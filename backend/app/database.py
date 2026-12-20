import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()

database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise RuntimeError(
        "DATABASE_URL is missing. Configure it in the deployment environment "
        "or in backend/.env for local development."
    )


def normalize_database_url(value: str) -> URL:
    url = make_url(value)
    if url.drivername in {"postgres", "postgresql"}:
        return url.set(drivername="postgresql+psycopg")
    return url


DATABASE_URL = normalize_database_url(database_url)
engine_options = {"pool_pre_ping": True}
if os.getenv("VERCEL") == "1" and DATABASE_URL.get_backend_name() == "postgresql":
    engine_options.update(pool_size=1, max_overflow=0)
    if "sslmode" not in DATABASE_URL.query:
        DATABASE_URL = DATABASE_URL.update_query_dict({"sslmode": "require"})
    if (
        DATABASE_URL.port == 6543
        and DATABASE_URL.host
        and "pooler.supabase.com" in DATABASE_URL.host
    ):
        engine_options["connect_args"] = {"prepare_threshold": None}

engine = create_engine(DATABASE_URL, **engine_options)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
