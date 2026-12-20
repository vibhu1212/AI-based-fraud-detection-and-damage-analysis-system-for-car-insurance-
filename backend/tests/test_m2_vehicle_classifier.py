from types import SimpleNamespace

from app.services.vehicle_classifier import VehicleClassifier


class _FakeModel:
    def __init__(self, label, confidence=0.91):
        self.names = {0: label}
        self.confidence = confidence

    def __call__(self, _image_path, **_kwargs):
        probs = SimpleNamespace(top1=0, top1conf=self.confidence)
        return [SimpleNamespace(probs=probs)]


def _classifier(label, confidence=0.91):
    classifier = VehicleClassifier.__new__(VehicleClassifier)
    classifier.model = _FakeModel(label, confidence)
    return classifier


def test_m2_unknown_model_label_is_not_silently_mapped_to_car():
    result = _classifier("hovercraft").classify("unused.jpg")

    assert result["vehicle_type"] == "UNKNOWN"
    assert result["display_name"] == "UNKNOWN"
    assert result["needs_review"] is True


def test_m2_known_label_mapping_is_case_insensitive():
    result = _classifier("Cars").classify("unused.jpg")

    assert result["vehicle_type"] == "CAR"
    assert result["needs_review"] is False


def test_m2_low_confidence_is_marked_for_review():
    result = _classifier("motorbike", confidence=0.12).classify("unused.jpg")

    assert result["vehicle_type"] == "MOTORCYCLE"
    assert result["low_confidence"] is True
    assert result["needs_review"] is True
