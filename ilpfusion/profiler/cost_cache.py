"""SQLite index of immutable, digest-checked Nsight measurement directories."""

from pathlib import Path
from contextlib import closing
import sqlite3

from ilpfusion.benchmark.artifact import sha256
from .evidence import read_measurement


class CostCache:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS measurements (cache_key TEXT PRIMARY KEY, directory TEXT NOT NULL, result_sha256 TEXT NOT NULL)")

    def get(self, key):
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute("SELECT directory,result_sha256 FROM measurements WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        directory = Path(row[0])
        try:
            if sha256(directory / "result.json") != row[1] or read_measurement(directory)["cache_key"] != key:
                return None
        except (OSError, ValueError, KeyError, sqlite3.Error):
            return None
        return directory

    def put(self, directory):
        directory = Path(directory).resolve()
        measurement = read_measurement(directory)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO measurements VALUES (?,?,?)",
                               (measurement["cache_key"], str(directory), sha256(directory / "result.json")))
