
from unittest.mock import patch, MagicMock

from app.services.system_health import check_chromadb_health


# TEST 1: Missing storage directory
with patch(
    "app.services.system_health.STORAGE_PATH"
) as mock_path:

    mock_path.is_dir.return_value = False

    result = check_chromadb_health()

    print("Missing storage:", result)

    assert result["status"] == "unhealthy"
    assert "not found" in result["message"].lower()

print("Missing storage test passed.")


# TEST 2: Missing collection
mock_collection_client = MagicMock()

mock_collection_client.get_collection.side_effect = Exception(
    "Collection does not exist"
)

with patch(
    "app.services.system_health.STORAGE_PATH"
) as mock_path, patch(
    "app.services.system_health.chroma_client",
    mock_collection_client
):

    mock_path.is_dir.return_value = True

    result = check_chromadb_health()

    print("Missing collection:", result)

    assert result["status"] == "unhealthy"

    mock_collection_client.get_collection.assert_called_once_with(
        name="knowledge_base"
    )

print("Missing collection test passed.")
print("All ChromaDB failure tests passed.")
