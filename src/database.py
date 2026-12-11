import sqlite3
import pandas as pd
import os
import shutil
import tempfile

# Each project keeps its own SQLite file. SQLite can be unreliable on network or
# cloud-synced folders, so the database is built in the system temp folder and
# copied to outputs/data.db when done.
_TMP_DB = os.path.join(tempfile.gettempdir(), os.path.basename(os.getcwd()) + '_data.db')
DB_PATH = os.path.join('outputs', 'data.db')


def get_connection():
    """Return a connection to the local-disk SQLite database."""
    return sqlite3.connect(_TMP_DB)


def save_to_db(df, table_name, if_exists='replace'):
    """Persist a DataFrame as a SQLite table, then copy db to outputs/."""
    conn = get_connection()
    df.to_sql(table_name, conn, if_exists=if_exists, index=False)
    conn.close()
    # Copy db file to outputs/ folder so it ships with the project
    os.makedirs('outputs', exist_ok=True)
    try:
        shutil.copy2(_TMP_DB, DB_PATH)
    except Exception:
        pass  # outputs/ may be on a restricted filesystem; temp copy is still usable
    print(f"  [SQLite] Saved {len(df):,} rows → '{table_name}' ({DB_PATH})")
    return _TMP_DB


def query(sql, params=None):
    """Execute a SQL query and return results as a DataFrame."""
    conn = get_connection()
    result = pd.read_sql_query(sql, conn, params=params or [])
    conn.close()
    return result
