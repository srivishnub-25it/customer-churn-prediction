from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, scoped_session, sessionmaker

from config import Config

Base = declarative_base()

_engine = None
_session_factory = None
SessionLocal = None


def init_engine(database_uri: str | None = None):
    """Initialize SQLAlchemy engine and scoped session factory."""
    global _engine, _session_factory, SessionLocal

    uri = database_uri or Config.SQLALCHEMY_DATABASE_URI
    connect_args = {"check_same_thread": False} if uri.startswith("sqlite") else {}
    _engine = create_engine(uri, connect_args=connect_args, future=True)

    if uri.startswith("sqlite"):
        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    _session_factory = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    SessionLocal = scoped_session(_session_factory)
    return _engine


def get_engine():
    if _engine is None:
        return init_engine()
    return _engine


def get_session():
    if SessionLocal is None:
        init_engine()
    return SessionLocal()


def remove_session(exception=None):
    if SessionLocal is not None:
        SessionLocal.remove()


def init_db(database_uri: str | None = None):
    """Create database tables if they do not exist."""
    import models  # noqa: F401
    engine = init_engine(database_uri)
    Base.metadata.create_all(bind=engine)
    return engine
