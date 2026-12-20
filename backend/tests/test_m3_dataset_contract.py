"""The owner rule for M3, as an executable test.

    "make sure we do not drop any classes in the training of the models,
     as these are IRDAI approved classes and are important for part
     segmentation"

That rule previously lived only in a code review. These tests fail the build
if a future edit to ``prepare_m3_roboflow.py`` (or a re-download that changes
the corpus) loses any of the 35 part classes from any split, corrupts a
polygon, or lets images and labels drift apart.

Revised 2026-10-02 for task T-01 (``docs/issue_register.md`` §D) on the
owner's explicit instruction: the M3 label space is **parts only**. The five
``Damage *`` classes were never parts — M4 was publishing them as
``part_name`` in the UI, and M5 looked those names up to build its *undamaged*
reference ring, tying the reference to the damaged blob itself. That
supersedes the "keep all 40" reading of the quoted rule **for M3 only**; the
constraint stays recorded against everything already published. Any of the 35
part classes going missing still fails the build, and a damage class
*reappearing* now fails it too.

The dataset is data, not code, so every test skips cleanly when it has not
been built.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

EXPECTED_NC = 35

# The canonical order. Kept literal (not imported from the prep script) so the
# test does not simply agree with whatever the script currently believes.
UNIFIED_CLASSES = [
    "AC Condenser", "Alloy Wheel", "B-Pillar - Between doors", "CV Axle Joint",
    "Catalytic Converter", "Cooling Fan Assembly", "Dashboard Airbag",
    "Door Handle", "Engine Mounts", "Exhaust Muffler", "Front Bumper Cover",
    "Front Control Arm", "Front Door", "Front Fender", "Front Grille",
    "Headlight Assembly", "Hood -Bonnet", "Oil Pan Sump",
    "Plug in Hybrid Electric Vehicle", "Quarter Panel - Rear Side", "Radiator",
    "Radiator fan", "Rear Bumper Cover", "Rear Door", "Rocker Panel Running Board",
    "Shock Absorber Strut", "Side View Mirror", "Steering Wheel Airbag",
    "Tailgate Boot Lid", "Taillight Assembly", "Ultrasonic Parking Sensors",
    "Warning Triangle Holder", "Weather Stripping", "Window Glass- Side", "Windshield",
]
# T-01: these must never come back into M3's label space.
REMOVED_DAMAGE_CLASSES = [
    "Damage Crack", "Damage Dent", "Damage Missing",
    "Damage Scratch", "Damage Shatter",
]
SPLITS = ("train", "val", "test")


@pytest.fixture(scope="module")
def prepared(repo_root):
    root = repo_root / "backend" / "datasets" / "prepared" / "m3_roboflow"
    if not (root / "manifest.json").exists():
        pytest.skip("m3_roboflow dataset not built — run backend/scripts/prepare_m3_roboflow.py")
    return root


@pytest.fixture(scope="module")
def manifest(prepared):
    return json.loads((prepared / "manifest.json").read_text())


def test_manifest_records_every_part_class(manifest):
    """No part class may end up with zero instances."""
    counts = manifest["per_class_instances_total"]
    assert len(counts) == EXPECTED_NC, f"expected {EXPECTED_NC} classes, got {len(counts)}"
    assert sorted(counts) == sorted(UNIFIED_CLASSES), "class names drifted from the part list"
    zero = [c for c, n in counts.items() if n == 0]
    assert not zero, f"part classes with ZERO instances: {zero}"


@pytest.mark.parametrize("split", SPLITS)
def test_every_part_class_is_present_in_every_split(manifest, split):
    """The owner rule: a class must be trained on *and* evaluated."""
    counts = manifest["per_split_per_class_instances"][split]
    assert sorted(counts) == sorted(UNIFIED_CLASSES)
    zero = [c for c, n in counts.items() if n == 0]
    assert not zero, f"part classes absent from the {split} split: {zero}"


def test_data_yaml_declares_35_classes_in_canonical_order(prepared):
    data = yaml.safe_load((prepared / "data.yaml").read_text())
    assert data["nc"] == EXPECTED_NC
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    assert names == UNIFIED_CLASSES, "data.yaml class order differs from the part list"


def test_damage_classes_are_absent_from_the_label_space(prepared, manifest):
    """T-01: M3 never predicts a damage type.

    Guards both the written ``data.yaml`` and the label files themselves — a
    damage class index must not survive anywhere in the prepared set.
    """
    data = yaml.safe_load((prepared / "data.yaml").read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    leaked = [n for n in REMOVED_DAMAGE_CLASSES if n in names]
    assert not leaked, f"damage classes present in data.yaml: {leaked}"
    assert not (set(names) & set(REMOVED_DAMAGE_CLASSES))

    space = manifest.get("label_space", {})
    assert space.get("nc") == EXPECTED_NC, "manifest does not record the 35-class space"
    assert sorted(space.get("removed_classes", [])) == sorted(REMOVED_DAMAGE_CLASSES), (
        "manifest does not record which classes T-01 removed"
    )

    # every label line must index into the 35-part space
    for split in SPLITS:
        for path in (prepared / "labels" / split).glob("*.txt"):
            for line in path.read_text().splitlines():
                parts = line.split()
                if parts:
                    assert int(parts[0]) < EXPECTED_NC, f"{path.name}: damage-class index {parts[0]}"


def test_images_and_labels_are_paired(prepared):
    for split in SPLITS:
        imgs = {p.stem for p in (prepared / "images" / split).iterdir()}
        lbls = {p.stem for p in (prepared / "labels" / split).iterdir()}
        assert imgs == lbls, (
            f"{split}: {len(imgs - lbls)} images without labels, "
            f"{len(lbls - imgs)} labels without images"
        )


def test_label_files_are_in_range_polygons(prepared):
    """Every class index in [0, 35) and every polygon valid for YOLO.

    The first draft of the prep script emitted 58 polygons whose corners fell
    outside [0, 1] because a bounding box hugging the image edge converts to
    corners at e.g. -0.0031. This is the guard for that class of bug.
    """
    bad_index, bad_shape, bad_range, instances = 0, 0, 0, 0
    for split in SPLITS:
        for path in (prepared / "labels" / split).glob("*.txt"):
            for line in path.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                instances += 1
                try:
                    cls = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    bad_shape += 1
                    continue
                if not (0 <= cls < EXPECTED_NC):
                    bad_index += 1
                if len(coords) < 6 or len(coords) % 2:
                    bad_shape += 1
                elif any(not 0.0 <= c <= 1.0 for c in coords):
                    bad_range += 1

    assert instances > 0, "dataset has no instances"
    assert bad_index == 0, f"{bad_index} labels reference a class outside 0..34"
    assert bad_shape == 0, f"{bad_shape} malformed label lines"
    assert bad_range == 0, f"{bad_range} polygon coordinates outside [0, 1]"


def test_no_empty_label_images_were_kept(prepared, manifest):
    """Empty labels are skipped video frames, not negatives — two were
    inspected and both contained IRDAI parts (Dashboard Airbag; Hood/Radiator/
    AC Condenser). Keeping them supervises towards background."""
    empties = [
        p for split in SPLITS
        for p in (prepared / "labels" / split).glob("*.txt")
        if not p.read_text().strip()
    ]
    if not manifest["empty_label_images"]["kept"]:
        assert not empties, f"empty-label images present despite being dropped: {empties[:5]}"


def test_non_irdai_annotations_were_recorded_not_silently_lost(manifest):
    """`Roof`, `Front Radar Sensor`, `frr` — and since T-01 the five damage
    classes — sit outside the 35-class part label space.

    They may be retired, but the decision must be written down with counts so
    it is auditable and reversible.
    """
    retired = manifest.get("retired_non_irdai", {})
    for src, names in retired.items():
        for name, count in names.items():
            assert name not in UNIFIED_CLASSES, (
                f"{src} retired '{name}', which IS one of the 35 part classes"
            )
            assert count > 0


def test_ac_abbreviation_was_aliased_not_dropped(manifest):
    """`ac` coexists with `AC Condenser` in my-first-project-hqtaq — dropping
    it would discard IRDAI annotation data."""
    aliased = manifest.get("aliased_instances", {})
    flat = {k: v for names in aliased.values() for k, v in names.items()}
    if flat:
        assert "ac" in flat, f"unexpected alias set: {flat}"
        assert flat["ac"] > 0
