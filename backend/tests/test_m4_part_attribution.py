"""M4 must never publish a damage class as the vehicle *part*.

The owner reported part labels such as ``#4 Damage Missing`` in the UI. M3's
label space mixes 35 vehicle parts with 5 damage classes, and M4 picked the
highest-overlapping M3 segment as ``part_name`` — damage class included. That
is wrong twice over:

  * the UI shows a damage *type* where a panel name belongs; and
  * M5 looks ``part_name`` up in ``roi.build_part_mask`` to constrain its
    reference ring to the undamaged panel, so a damage label would tie the
    "undamaged reference" to the damaged blob itself.

``DAMAGE_CLASS_LABELS`` in ``modules/m4_damage/service.py`` is the guard's
source of truth; this test keeps it pinned to the real dataset label list so
it cannot silently drift.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services.damage_analyzer_enhanced import DAMAGE_CLASS_LABELS

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_YAML = BACKEND_DIR / "datasets" / "prepared" / "m3_roboflow" / "data.yaml"


def _m3_names() -> list[str]:
    if not DATA_YAML.exists():
        pytest.skip("prepared M3 dataset not present")
    import yaml

    return list(yaml.safe_load(DATA_YAML.read_text()).get("names") or [])


def test_guard_covers_exactly_the_dataset_damage_classes():
    """The guard must equal the dataset's damage classes — not a hand-typed subset."""
    names = _m3_names()
    if not names:
        pytest.skip("no class list available")

    in_dataset = {n for n in names if str(n).startswith("Damage ")}
    if in_dataset:
        # 40-class dataset (before owner task T-01 removes them).
        assert DAMAGE_CLASS_LABELS == in_dataset, (
            f"M4's damage-label guard {sorted(DAMAGE_CLASS_LABELS)} does not match "
            f"the M3 label list {sorted(in_dataset)}"
        )
    else:
        # T-01 has landed: M3 no longer trains damage classes at all. The guard
        # stays (models trained before the change are still served) and must
        # keep naming classes the dataset could actually produce.
        assert all(x.startswith("Damage ") for x in DAMAGE_CLASS_LABELS)


def test_m3_label_space_is_parts_only_after_t01():
    """Post T-01 (2026-10-02) M3's label space is parts only: 35 unique names
    and no ``Damage *`` entry.

    Before the decision this test asserted the *opposite* — that the five
    damage classes were still in M3's space — because M4 was publishing them
    as ``part_name``. T-01 supersedes that reading (docs/issue_register.md §D).
    A 40-class ``data.yaml`` still on disk is a pre-T-01 build and skips here
    with a message rather than passing silently.
    """
    names = _m3_names()
    if not names:
        pytest.skip("no class list available")
    if len(names) == 40:
        pytest.skip("stale pre-T-01 40-class build on disk — "
                    "re-run backend/scripts/prepare_m3_roboflow.py")
    assert len(names) == 35, f"expected 35 part classes, got {len(names)}"
    assert len(set(names)) == len(names), "duplicate class names in the M3 label list"
    damage = {n for n in names if str(n).startswith("Damage ")}
    assert not damage, f"damage classes back in M3's label space: {sorted(damage)}"
