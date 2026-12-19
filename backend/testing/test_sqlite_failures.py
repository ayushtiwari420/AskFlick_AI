
from contextlib import closing
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

from app.services.system_health import check_sqlite_health


# TEST 1: Missing database
with patch("app.services.system_health.DB_PATH") as mock_path:
    mock_path.is_file.return_value = False

    result = check_sqlite_health()

    print("Missing database:", result)

    assert result["status"] == "unhealthy"
    assert "not found" in result["message"].lower()

print("Missing database test passed.")


# TEST 2: Missing required tables
with tempfile.TemporaryDirectory() as temp_dir:

    test_db = Path(temp_dir) / "test.db"

    # Create a database with only one required table.
    with closing(sqlite3.connect(test_db)) as conn:
        conn.execute("""
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY
            )
        """)

    with patch("app.services.system_health.DB_PATH", test_db):
        result = check_sqlite_health()

        print("Missing tables:", result)

        assert result["status"] == "unhealthy"
        assert result["missing_tables"] == [
            "conversations",
            "messages"
        ]

print("Missing required tables test passed.")
print("All SQLite failure tests passed.")
