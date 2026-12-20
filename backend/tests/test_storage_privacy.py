from app.services.storage import StorageService


def test_storage_object_key_omits_original_filename():
    service = object.__new__(StorageService)
    key = service.generate_object_key(
        "claim-id",
        "Asha-Patel-phone-9876543210.jpg",
        folder="original",
    )

    assert key.startswith("original/claim-id/")
    assert "Asha" not in key
    assert "9876543210" not in key
    assert key.endswith(".jpg") is False
