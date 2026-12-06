"""Connexion PostgreSQL tolérante : psycopg2 ou psycopg (v3)."""


def connect(dsn):
    try:
        import psycopg2  # type: ignore
    except ImportError:
        import psycopg  # type: ignore

        return psycopg.connect(dsn)
    return psycopg2.connect(dsn)


def fetch_dicts(dsn, sql, params=None):
    """Exécute une requête SELECT et renvoie une liste de dictionnaires."""
    conn = connect(dsn)
    try:
        cur = conn.cursor()
        cur.execute(sql, params or ())
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        cur.close()
        return rows
    finally:
        conn.close()
