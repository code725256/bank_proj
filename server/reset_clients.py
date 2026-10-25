"""Delete all client accounts from the bank database, keeping a backup.

Usage (from the bank_proj folder, with both servers stopped)::

    .venv\\Scripts\\python.exe -m server.reset_clients

The database file is copied to ``data/rbt_bank.backup-<time>.db`` first.
Administrators, the treasury and the money-supply journal stay; every tenge
held by clients returns to the treasury.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
import sys

from . import config
from .database import BankRepository


def backup(path: Path) -> Path:
    target = path.with_name(f"{path.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}")
    # sqlite's backup API copies a consistent snapshot even with WAL files.
    with sqlite3.connect(path) as source, sqlite3.connect(target) as copy:
        source.backup(copy)
    return target


def main(path: Path = config.DATABASE_PATH):
    path = Path(path)
    if not path.is_file():
        print(f"База не найдена: {path}")
        return 1
    saved = backup(path)
    repository = BankRepository(path)
    connection = repository.connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        result = repository.wipe_clients(connection)
        connection.commit()
    finally:
        connection.close()
    print(f"Резервная копия: {saved}")
    print(f"Удалено клиентов: {result['clients_deleted']}, операций: {result['transactions_deleted']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATABASE_PATH))
