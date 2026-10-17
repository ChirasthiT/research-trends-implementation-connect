"""Convert MySQL dump (db4hls.sql) to SQLite database using dsenv environment."""

from pathlib import Path
import sqlite3
import subprocess
import sys


def get_default_paths() -> tuple[Path, Path, Path]:
    """Resolve project paths for sql input, sqlite output, and converter."""
    repo_root = Path(__file__).resolve().parent.parent
    sql_path = repo_root / "data" / "db4hls.sql"
    db_path = repo_root / "data" / "db4hls.db"
    converter_path = repo_root / "scripts" / "mysql2sqlite"
    return sql_path, db_path, converter_path


def run_pipeline(sql_path: Path, db_path: Path, converter_path: Path) -> None:
    """Run converter script and pipe into sqlite3."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL dump not found at {sql_path}")
    if not converter_path.exists():
        raise FileNotFoundError(f"Converter script not found at {converter_path}")

    if db_path.exists():
        db_path.unlink()

    conv_proc = subprocess.Popen(
        [str(converter_path), str(sql_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sql_proc = subprocess.Popen(
        ["sqlite3", str(db_path)],
        stdin=conv_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if conv_proc.stdout:
        conv_proc.stdout.close()

    _, sql_err = sql_proc.communicate()
    _, conv_err = conv_proc.communicate()

    if conv_proc.returncode != 0:
        raise RuntimeError(f"Converter failed: {conv_err}")
    if sql_proc.returncode != 0:
        raise RuntimeError(f"SQLite import failed: {sql_err}")


def get_table_counts(db_path: Path) -> dict[str, int]:
    """Retrieve row counts for each user table in SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence' ORDER BY name;"
    )
    tables = [row[0] for row in cursor.fetchall()]

    counts: dict[str, int] = {}
    for table in tables:
        cursor.execute(f'SELECT COUNT(*) FROM "{table}"')
        counts[table] = cursor.fetchone()[0]

    conn.close()
    return counts


def run_integrity_check(db_path: Path) -> str:
    """Run SQLite integrity check."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("PRAGMA quick_check;")
    result = cursor.fetchone()[0]
    conn.close()
    return result


def main() -> None:
    """Execute import and print verification summary."""
    sql_path, db_path, converter_path = get_default_paths()
    print(f"Converting {sql_path} -> {db_path}...")
    run_pipeline(sql_path, db_path, converter_path)

    integrity = run_integrity_check(db_path)
    print(f"Database integrity quick_check: {integrity}")

    counts = get_table_counts(db_path)
    print(f"\nImported {len(counts)} tables successfully:")
    total_rows = 0
    for table, count in counts.items():
        total_rows += count
        print(f"  - {table}: {count:,} rows")
    print(f"\nTotal rows imported: {total_rows:,}")


if __name__ == "__main__":
    main()
