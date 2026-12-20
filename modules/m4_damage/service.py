"""M4 vehicle damage segmentation service.

The interim demo profile uses a six-output YOLO11x segmentation checkpoint:
crack, dent, glass shatter, lamp broken, scratch, and tire flat. Results retain
the checkpoint-native ``damage_class`` and the existing IRDAI-oriented
``damage_type`` field. The checkpoint is a temporary M4 demo model; its native
benchmark scores are not owned-data validation scores.
"""
import cv2
import numpy as np
import logging
import time
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

# ── Damage class definitions ────────────────────────────────────────────────
DAMAGE_CLASSES = [
    "broken-part", "dent", "light-damage", "major-damage",
    "paint-damage", "scratch", "windscreen-damage", "surface-damage",
]

# Severity weights per damage class (higher = more severe)
DAMAGE_SEVERITY = {
    "broken-part":      0.95,
    "major-damage":     0.90,
    "windscreen-damage": 0.85,
    "dent":             0.55,
    "paint-damage":     0.40,
    "light-damage":     0.35,
    "scratch":          0.25,
    "surface-damage":   0.35,
}

# Map damage classes to IRDAI-compatible damage type labels
IRDAI_DAMAGE_TYPE = {
    "crack": "crack",
    "glass shatter": "glass_break",
    "lamp broken": "partial_damage",
    "broken-part":      "replacement_required",
    "major-damage":     "complete_damage",
    "windscreen-damage": "glass_break",
    "dent":             "dent",
    "paint-damage":     "paint_damage",
    "light-damage":     "partial_damage",
    "scratch":          "scratch",
    "tire flat":        "tire_flat",
    # This model combines paint scrapes and scratches into one explicit class.
    "surface-damage":   "surface_damage",
}

# Map raw 14+ class names to implied part categories
IMPLIED_PART_CAT = {
    "Front-windscreen-damage":  "windshield",
    "Rear-windscreen-Damage":   "rear_window",
    "Headlight-damage":         "headlight",
    "Taillight-Damage":         "taillight",
    "Sidemirror-Damage":        "mirror",
    "Signlight-Damage":         "taillight",
    "RunningBoard-Damage":      "rocker_panel",
    "bonnet-dent":              "hood",
    "boot-dent":                "trunk",
    "doorouter-dent":           "door",
    "fender-dent":              "fender",
    "front-bumper-dent":        "front_bumper",
    "quaterpanel-dent":         "fender",
    "rear-bumper-dent":         "rear_bumper",
    "roof-dent":                "roof",
    "medium-Bodypanel-Dent":    "body",
    "pillar-dent":              "pillar",
    "Major-Rear-Bumper-Dent":   "rear_bumper",
    "doorouter-scratch":        "door",
    "front-bumper-scratch":     "front_bumper",
    "rear-bumper-scratch":      "rear_bumper",
}

# Parts that are considered glass (disallowed for dents/paint damage)
GLASS_PARTS = {"windshield", "rear_window"}

# Decision D-01: Roboflow label -> M4 class, matched BY NAME. The prepared
# dataset already trains on M4 names, so this table only matters if a checkpoint
# carries raw Roboflow names (e.g. a model trained before the rename) — mapping
# it here keeps such a checkpoint servable without ever guessing by index.
ROBOFLOW_NAME_ALIASES = {
    "Broken Part": "broken-part",
    "Crumpled": "major-damage",
    "Dent": "dent",
    "Light Damage": "light-damage",
    "Paint Damage": "paint-damage",
    "Scratch": "scratch",
    "Windscreen Damage": "windscreen-damage",
}
_ALIAS_BY_SLUG = {k.strip().lower().replace(" ", "-"): v
                  for k, v in ROBOFLOW_NAME_ALIASES.items()}

# M3's 40-class label space contains five *damage* classes alongside the 35
# vehicle parts. M3 is a part segmenter, so a segment named "Damage Missing" is
# evidence about damage, never the identity of the panel the damage sits on.
# Using one as ``part_name`` produced exactly the labels the owner reported
# ("#4 Damage Missing", alongside "vehicle_body"), and it is worse than a
# cosmetic problem: M5 looks the part name up to build its reference ring
# (roi.build_part_mask), so a damage label would constrain the "undamaged
# reference panel" to the damaged blob itself. See docs/issue_register.md
# T-01 for the dataset-side fix that removes these classes from M3 entirely.
DAMAGE_CLASS_LABELS = {
    "Damage Crack",
    "Damage Dent",
    "Damage Missing",
    "Damage Scratch",
    "Damage Shatter",
}

# ── Model paths ─────────────────────────────────────────────────────────────
# Use project root (robust to symlink resolution of __file__)
_ROOT_DIR = Path(__file__).resolve()
for _p in _ROOT_DIR.parents:
    if (_p / "backend" / "models").is_dir():
        _ROOT_DIR = _p
        break
else:
    _ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

_MODEL_DIR = _ROOT_DIR / "backend" / "models"

# Active local training checkpoint path (M4)
_LOCAL_TRAINING_BEST_PATH = _ROOT_DIR / "backend" / "runs" / "damage_seg" / "yolo11l_damage_seg_local" / "weights" / "best.pt"

# Interim M4 demo checkpoint. The six-class owned-data candidate remains a
# fallback until the corrected training dataset is complete and approved.
_M4_INTERIM_DEMO_PATH = _MODEL_DIR / "m4_interim_demo_yolo11x_seg.pt"
_RETRAIN_BEST_PATH = _MODEL_DIR / "m4_sixclass_oc017_best.pt"
_LEGACY_CYCLE2_BEST_PATH = _ROOT_DIR / "backend" / "runs" / "damage_seg" / "m4_yolo11l_seg_c2" / "weights" / "best.pt"


def _active_training_path() -> Path:
    """Return interim demo weights, then the six-class and legacy fallbacks.

    Kept as a function so tests can assert the precedence rule without needing
    either weight file to exist (backend/tests/test_m4_retrain_integration.py).
    """
    if _M4_INTERIM_DEMO_PATH.is_file() and _M4_INTERIM_DEMO_PATH.stat().st_size > 100_000:
        return _M4_INTERIM_DEMO_PATH
    if _RETRAIN_BEST_PATH.exists() and _RETRAIN_BEST_PATH.stat().st_size > 100_000:
        return _RETRAIN_BEST_PATH
    if _LEGACY_CYCLE2_BEST_PATH.exists() and _LEGACY_CYCLE2_BEST_PATH.stat().st_size > 100_000:
        return _LEGACY_CYCLE2_BEST_PATH
    return _LOCAL_TRAINING_BEST_PATH

# Production segmentation paths
_SEG_MODEL_PATH = _MODEL_DIR / "yolo11l_damage_seg.pt"
_SEG_MODEL_PATH_FALLBACK = _MODEL_DIR / "yolo11s_damage_seg.pt"
_PRETRAINED_MODEL_PATH = _MODEL_DIR / "yolov11n_damage_pretrained.pt"

# Thread lock and global cache for hot-reloading M4 models without request bottlenecks
_cache_lock = threading.Lock()
_MODEL_CACHE = {
    "seg_model": None,
    "det_model": None,
    "model_type": None,
    "loaded_model_path": None,
    "loaded_mtime": None,
}


class DamageAnalyzerEnhanced:
    """
    M4: Detects, segments, and classifies vehicle damage.

    Uses the configured YOLO segmentation checkpoint for polygon masks.
    If no trained model is available, returns no detections and an unavailable
    model status; it does not fabricate heuristic damage predictions.
    """

    CONF_THRESHOLD = 0.15
    IOU_THRESHOLD = 0.45
    MAX_DET = 100
    MIN_MASK_AREA_RATIO = 0.001   # Minimum 0.1% of image area
    MAX_MASK_AREA_RATIO = 0.60    # Maximum 60% of image area
    # D-22 (10 Nov 2026): per-class confidence floor for `dent`, SEG PATH ONLY
    # (the det fallback keeps its baseline gates — see _analyze_with_det).
    # Measured on the frozen val split (58 GT dents, full analyze() path,
    # warm timing): no floor = 11/58 dents (0.190 recall); seg-only 0.02
    # floor = 13/58 (0.224, +18% relative) with byte-identical non-dent
    # outputs (0 diffs / 109 imgs) and no latency change (318/181 ms vs
    # 327/184); dent FPs on clean images 0.65 -> 1.13 per img. Flooring
    # BOTH paths reached 14/58 but broke merge-NMS parity (2 non-dent
    # regions uncovered) and cost +235 ms/img — rejected. 0.01 added no
    # recall over 0.02 (+37% FP); 0.03 added nothing over 0.15. An E3-model
    # union was measured and rejected too (recall dropped to 0.172/0.155).
    # Every other class keeps CONF_THRESHOLD (0.15) unchanged.
    DENT_CONF_FLOOR = 0.02

    def __init__(self, min_confidence: Optional[float] = None):
        self.min_confidence = min_confidence or self.CONF_THRESHOLD
        self._seg_model = None
        self._det_model = None
        self._model_loaded = False
        self._model_type = None  # "seg", "det", or "heuristic"
        self._loaded_model_path = None

    @property
    def active_model(self) -> str:
        """Return the name/type of the actively loaded model."""
        self._load_models()
        if self._loaded_model_path:
            return Path(self._loaded_model_path).name
        return self._model_type or "heuristic"

    def is_available(self) -> bool:
        """Check if any segmentation or detection model weights are loaded successfully."""
        self._load_models()
        return self._model_type in ["seg", "det"]

    def _load_models(self):
        """Lazy-load and cache the best available model(s). Re-loads dynamically if training weights update."""
        global _MODEL_CACHE

        with _cache_lock:
            # Use the interim demo model until a corrected M4 training view
            # has been completed and a replacement is explicitly selected.
            active_path = _active_training_path()

            # Check if active training checkpoint exists
            best_exists = active_path.exists() and active_path.stat().st_size > 100_000
            current_mtime = active_path.stat().st_mtime if best_exists else None

            # Decide if reload is needed
            need_reload = False
            if best_exists:
                # If we haven't loaded from training path, or the modification time has changed
                if (_MODEL_CACHE["loaded_model_path"] != str(active_path) or
                    _MODEL_CACHE["loaded_mtime"] != current_mtime):
                    need_reload = True
                    logger.info("[M4] Active training weights updated or first load. Reloading...")
            else:
                # No training checkpoint exists. If we don't have anything cached, or the cached model was from the training path, load production/fallback
                if _MODEL_CACHE["seg_model"] is None or _MODEL_CACHE["loaded_model_path"] == str(active_path):
                    need_reload = True
                    logger.info("[M4] No active training weights. Loading production/fallback model...")

            if not need_reload:
                # Re-use cached models
                self._seg_model = _MODEL_CACHE["seg_model"]
                self._det_model = _MODEL_CACHE["det_model"]
                self._model_type = _MODEL_CACHE["model_type"]
                self._loaded_model_path = _MODEL_CACHE["loaded_model_path"]
                self._model_loaded = True
                return

            # Perform the actual loading
            seg_loaded = False
            loaded_path = None
            seg_model = None

            # 1. Try to load the active local training checkpoint first
            if best_exists:
                try:
                    from ultralytics import YOLO
                    seg_model = YOLO(str(active_path))
                    seg_loaded = True
                    loaded_path = str(active_path)
                    logger.info(f"[M4] Loaded active training checkpoint: {active_path}")
                except Exception as e:
                    logger.warning(f"[M4] Failed to load active training checkpoint: {e}")

            # 2. Try to load production yolo11l-seg model
            if not seg_loaded and _SEG_MODEL_PATH.exists() and _SEG_MODEL_PATH.stat().st_size > 100_000:
                try:
                    from ultralytics import YOLO
                    seg_model = YOLO(str(_SEG_MODEL_PATH))
                    seg_loaded = True
                    loaded_path = str(_SEG_MODEL_PATH)
                    logger.info(f"[M4] Loaded production seg model: {_SEG_MODEL_PATH.name}")
                except Exception as e:
                    logger.warning(f"[M4] Failed to load production seg model: {e}")

            # 3. Try fallback yolo11s-seg model
            if not seg_loaded and _SEG_MODEL_PATH_FALLBACK.exists() and _SEG_MODEL_PATH_FALLBACK.stat().st_size > 100_000:
                try:
                    from ultralytics import YOLO
                    seg_model = YOLO(str(_SEG_MODEL_PATH_FALLBACK))
                    seg_loaded = True
                    loaded_path = str(_SEG_MODEL_PATH_FALLBACK)
                    logger.info(f"[M4] Loaded fallback seg model: {_SEG_MODEL_PATH_FALLBACK.name}")
                except Exception as e:
                    logger.warning(f"[M4] Failed to load fallback seg model: {e}")

            # 4. Try to load detection-only model as fallback
            det_model = None
            det_loaded = False
            standalone_seg_active = (
                seg_loaded and loaded_path is not None
                and Path(loaded_path).resolve() in {_RETRAIN_BEST_PATH.resolve(), _M4_INTERIM_DEMO_PATH.resolve()}
            )
            if standalone_seg_active:
                logger.info("[M4] Standalone segmentation model is active; skipping the legacy detection-model union.")
            elif _PRETRAINED_MODEL_PATH.exists():
                try:
                    from ultralytics import YOLO
                    det_model = YOLO(str(_PRETRAINED_MODEL_PATH))
                    det_loaded = True
                    logger.info(f"[M4] Loaded detection-only model: {_PRETRAINED_MODEL_PATH.name}")
                except Exception as e:
                    logger.warning(f"[M4] Failed to load det model: {e}")

            if seg_loaded:
                model_type = "seg"
            elif det_loaded:
                model_type = "det"
            else:
                model_type = "heuristic"

            # Update global cache
            _MODEL_CACHE["seg_model"] = seg_model
            _MODEL_CACHE["det_model"] = det_model
            _MODEL_CACHE["model_type"] = model_type
            _MODEL_CACHE["loaded_model_path"] = loaded_path
            _MODEL_CACHE["loaded_mtime"] = current_mtime

            # Update instance fields
            self._seg_model = seg_model
            self._det_model = det_model
            self._model_type = model_type
            self._loaded_model_path = loaded_path
            self._model_loaded = True

    # ── Public API ──────────────────────────────────────────────────────────

    def analyze(
        self,
        image: np.ndarray,
        parts: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze damage on a vehicle image.

        Args:
            image: BGR image (numpy array)
            parts: M3-detected parts list (each with 'name', 'polygon', 'confidence')

        Returns:
            {
                "damages": [...],
                "severity": {...},
                "total_damages": int,
                "model_used": str,
                "damage_masks": [np.ndarray, ...],
            }
        """
        self._load_models()
        t0 = time.time()

        seg_damages = []
        det_damages = []

        # 1. Run segmentation model if loaded
        if self._seg_model is not None:
            seg_damages = self._analyze_with_seg(image, conf=self.min_confidence)

        # 2. Run detection-only model if loaded
        if self._det_model is not None:
            det_damages = self._analyze_with_det(image, conf=self.min_confidence)

        # If BOTH models were run and both found zero detections *at the baseline
        # gate*, retry with a lower baseline confidence. D-22: floored low-conf
        # `dent` candidates are ignored for this decision, otherwise the dent
        # fix would silently cost the 0.08–0.15 non-dent pickups the retry
        # used to make on images whose first pass came up empty.
        total_found = sum(
            1 for d in (*seg_damages, *det_damages)
            if float(d.get("confidence", 0.0)) >= self.min_confidence
        )
        if total_found == 0 and self.min_confidence > 0.08:
            logger.info(f"[M4] No detections found at baseline conf={self.min_confidence}. Retrying with fallback conf=0.08")
            if self._seg_model is not None:
                seg_damages = self._analyze_with_seg(image, conf=0.08)
            if self._det_model is not None:
                det_damages = self._analyze_with_det(image, conf=0.08)

        # 3. Merge predictions
        if self._seg_model is not None and self._det_model is not None:
            damages = self._merge_damages(seg_damages, det_damages)
            model_used = "merged"
        elif self._seg_model is not None:
            damages = seg_damages
            model_used = "seg"
        elif self._det_model is not None:
            damages = det_damages
            model_used = "det"
        else:
            damages = []
            model_used = "unavailable"

        # Filter model detections by area constraints. Heuristic image edges are
        # not ground-truth damage and are never substituted for model output.
        h, w = image.shape[:2]
        img_area = h * w
        damages = [
            d for d in damages
            if self._validate_area(d, img_area)
        ]

        # Associate damages with M3 parts
        if parts:
            damages = self._assign_parts_to_damages(damages, parts, image.shape[:2])

        # Add per-damage severity label and backward-compatible keys
        for d in damages:
            score = d.get("severity_score", 0)
            if score >= 0.70:
                d["severity"] = "severe"
            elif score >= 0.45:
                d["severity"] = "moderate"
            elif score >= 0.20:
                d["severity"] = "minor"
            else:
                d["severity"] = "negligible"
            d["part"] = d.get("part_name", "unknown")
            d["damage_index"] = damages.index(d)
            mask_area = d.get("mask_area_px", 0)
            d["area_percentage"] = round((mask_area / img_area) * 100, 2) if img_area > 0 else 0.0

        # Compute overall severity
        severity = self._compute_overall_severity_enhanced(damages, image)

        elapsed = time.time() - t0
        logger.info(
            f"[M4] {len(damages)} damages detected in {elapsed:.2f}s "
            f"(model={model_used})"
        )

        return {
            "damages": damages,
            "severity": severity,
            "total_damages": len(damages),
            "model_used": model_used,
            "model_profile": (
                "m4_interim_demo_yolo11x_seg"
                if self._loaded_model_path == str(_M4_INTERIM_DEMO_PATH)
                else "m4_configured_checkpoint" if self._loaded_model_path else "unavailable"
            ),
            "model_class_names": self._checkpoint_class_names(),
            "inference_time_ms": round(elapsed * 1000, 1),
            "damage_class_counts": self._count_classes(damages),
            "confidence_threshold": self.min_confidence,
        }

    # ── Segmentation inference ──────────────────────────────────────────────

    def _seg_class_name(self, result, cls_id: int) -> Optional[str]:
        """Resolve a segmentation class id to an M4 damage class **by name**.

        Finding A-05 (M4_AUDIT_REPORT.md): the old code did
        ``DAMAGE_CLASSES[cls_id]``, which silently relabels every detection
        whenever the checkpoint's class order differs from this module's order —
        exactly the situation the new dataset creates (the Roboflow export puts
        ``Crumpled`` at index 1 while M4 puts ``major-damage`` at index 3).

        Resolution order:
          1. ``result.names[cls_id]`` — the checkpoint's own label space, which
             is the authority for what the model actually predicts;
          2. a slugified match against :data:`DAMAGE_CLASSES`
             (``Major Damage``/``major_damage`` -> ``major-damage``);
          3. ``None`` — never a positional guess. An unresolvable id is skipped
             and logged, because a wrong label is worse than a missing one.
        """
        raw = None
        names = getattr(result, "names", None)
        try:
            if isinstance(names, dict):
                raw = names.get(int(cls_id))
            elif isinstance(names, (list, tuple)) and int(cls_id) < len(names):
                raw = names[int(cls_id)]
        except Exception:                            # noqa: BLE001
            raw = None

        if raw is None:
            logger.warning("[M4] skipping class id %s because checkpoint class names are unavailable", cls_id)
            return None

        if getattr(self, "_loaded_model_path", None) == str(_M4_INTERIM_DEMO_PATH):
            native = {"crack", "dent", "glass shatter", "lamp broken", "scratch", "tire flat"}
            if raw in native:
                return raw

        if raw in DAMAGE_CLASSES:
            return raw

        if raw in ROBOFLOW_NAME_ALIASES:              # decision D-01, by name
            return ROBOFLOW_NAME_ALIASES[raw]

        slug = str(raw).strip().lower().replace("_", "-").replace(" ", "-")
        if slug in DAMAGE_CLASSES:
            return slug
        if slug in _ALIAS_BY_SLUG:
            return _ALIAS_BY_SLUG[slug]

        logger.warning("[M4] skipping detection with unknown class name %r (id %s)",
                       raw, cls_id)
        return None

    def _checkpoint_class_names(self) -> List[str]:
        """Return class names from the loaded checkpoint without positional assumptions."""
        names = getattr(self._seg_model, "names", None)
        if isinstance(names, dict):
            return [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
        if isinstance(names, (list, tuple)):
            return [str(name) for name in names]
        return []

    def _class_conf_floor(self, class_name: Optional[str], requested: float) -> float:
        """Confidence bar for one predicted class (post-predict gate, D-22).

        ``dent`` is admitted down to :attr:`DENT_CONF_FLOOR` (never above the
        requested confidence); every other class keeps ``requested`` exactly,
        so the global operating point (0.15) is unchanged for non-dent damage.
        """
        if class_name is not None and str(class_name).strip().lower() == "dent":
            return min(float(requested), self.DENT_CONF_FLOOR)
        return float(requested)

    def _analyze_with_seg(self, image: np.ndarray, conf: Optional[float] = None) -> List[Dict]:
        """Run YOLO segmentation model and extract polygon masks."""
        confidence = conf if conf is not None else self.min_confidence
        # D-22: one predict pass at the lowest per-class bar (the dent floor);
        # non-dent classes are re-gated to `confidence` inside the loop below.
        # Identical to predicting at `confidence` for non-dent boxes, because
        # NMS never lets a lower-confidence candidate suppress a kept box.
        results = self._seg_model.predict(
            image,
            conf=min(confidence, self.DENT_CONF_FLOOR),
            iou=self.IOU_THRESHOLD,
            max_det=self.MAX_DET,
            imgsz=640 if self._loaded_model_path == str(_M4_INTERIM_DEMO_PATH) else 736,
            verbose=False,
        )

        damages = []
        for result in results:
            if result.masks is None or result.boxes is None:
                continue

            # D-22 perf: keep masks on-device and transfer only boxes that pass
            # the per-class gates below — a low-conf pass can return ~100 masks,
            # and moving all of them to CPU dominated inference latency.
            masks = result.masks.data   # (N, H, W) tensor; moved per kept box
            masks_xy = None             # D-22 perf: fetched once (property recomputes per access)
            boxes = result.boxes
            classes = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()

            for i in range(len(classes)):
                cls_id = classes[i]
                cls_name = self._seg_class_name(result, cls_id)
                if cls_name is None:
                    continue

                conf = float(confidences[i])
                if conf < self._class_conf_floor(cls_name, confidence):
                    continue  # D-22: non-dent below global bar, dent below floor
                mask = masks[i]  # (H, W) — transfer this one mask only (D-22 perf)
                if hasattr(mask, "cpu"):
                    mask = mask.detach().cpu().numpy()

                # Extract polygon directly from result.masks.xy if available, otherwise fallback
                polygon_img = []
                if masks_xy is None:
                    masks_xy = result.masks.xy   # single fetch for the whole result (D-22 perf)
                if len(masks_xy) > i:
                    poly_xy = masks_xy[i]
                    if len(poly_xy) >= 3:
                        pts = np.array(poly_xy, dtype=np.int32).reshape((-1, 1, 2))
                        epsilon = 0.005 * cv2.arcLength(pts, True)
                        approx = cv2.approxPolyDP(pts, epsilon, True)
                        polygon_img = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]

                if len(polygon_img) < 3:
                    polygon = self._mask_to_polygon(mask)
                    if polygon is not None and len(polygon) >= 3:
                        mask_h, mask_w = mask.shape
                        img_h, img_w = image.shape[:2]
                        scale_x = img_w / mask_w
                        scale_y = img_h / mask_h
                        polygon_img = [
                            (int(x * scale_x), int(y * scale_y)) for x, y in polygon
                        ]
                    else:
                        continue

                bbox = xyxy[i].tolist()
                bbox = [int(v) for v in bbox]

                damages.append({
                    "damage_type": IRDAI_DAMAGE_TYPE.get(cls_name, cls_name),
                    "damage_class": cls_name,
                    "raw_damage_class": cls_name,
                    "confidence": round(conf, 3),
                    "bounding_box": bbox,
                    "polygon": polygon_img,
                    "mask_area_px": int(cv2.contourArea(np.array(polygon_img, dtype=np.int32))) if len(polygon_img) >= 3 else int(np.sum(mask > 0.5)),
                    "severity_score": DAMAGE_SEVERITY.get(cls_name, 0.5) * conf,
                    "part_name": "unknown",
                })

        return damages

    # ── Detection-only inference (fallback) ─────────────────────────────────

    def _analyze_with_det(self, image: np.ndarray, conf: Optional[float] = None) -> List[Dict]:
        """Fallback: bbox-only detection (no polygon masks)."""
        confidence = conf if conf is not None else self.min_confidence
        # D-22: the det path intentionally does NOT get the dent floor — the
        # seg path supplies the floored dents. Keeping det at `confidence`
        # preserves two measured invariants: (1) its output is byte-identical
        # to pre-fix, so `_merge_damages` runs its NMS on exactly the same
        # inputs as before (det-empty images early-return without NMS), and
        # (2) its ~60 ms/box polygon refinement is not paid for low-conf
        # candidates (stage-timed: 148 ms → 369 ms/img when det was floored).
        results = self._det_model.predict(
            image,
            conf=confidence,
            iou=self.IOU_THRESHOLD,
            max_det=self.MAX_DET,
            verbose=False,
        )

        damages = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            classes = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()

            for i in range(len(classes)):
                cls_id = classes[i]
                # Map 14-class model to our 7 classes
                raw_name = result.names.get(cls_id, f"class_{cls_id}")
                cls_name = self._map_14class_to_7class(raw_name)
                if cls_name is None:
                    continue

                conf = float(confidences[i])
                if conf < confidence:
                    continue  # D-22: det keeps baseline gates (dent floor is seg-only)
                bbox = [int(v) for v in xyxy[i].tolist()]

                # Generate refined organic polygon from bbox
                polygon = self._extract_refined_polygon(image, bbox, cls_name)

                # Calculate mask area from polygon
                mask_area = int(cv2.contourArea(np.array(polygon, dtype=np.int32))) if len(polygon) >= 3 else 0
                if mask_area == 0:
                    x1, y1, x2, y2 = bbox
                    mask_area = (x2 - x1) * (y2 - y1)

                damages.append({
                    "damage_type": IRDAI_DAMAGE_TYPE.get(cls_name, cls_name),
                    "damage_class": cls_name,
                    "raw_damage_class": raw_name,
                    "confidence": round(conf, 3),
                    "bounding_box": bbox,
                    "polygon": polygon,
                    "mask_area_px": mask_area,
                    "severity_score": DAMAGE_SEVERITY.get(cls_name, 0.5) * conf,
                    "part_name": "unknown",
                })

        return damages

    def _extract_refined_polygon(self, image: np.ndarray, bbox: List[int], damage_class: str) -> List[Tuple[int, int]]:
        """
        Extract a high-fidelity, organic-looking polygon mask inside a bounding box.
        Uses padded crop to avoid border gradient artifacts, and filters individual contour
        points near the borders rather than discarding entire contours.
        Falls back to a smooth, premium organic ellipse if no distinct shape is resolved.
        """
        x1, y1, x2, y2 = map(int, bbox)
        img_h, img_w = image.shape[:2]

        # Security boundaries check
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))
        w_orig, h_orig = x2 - x1, y2 - y1

        fallback_rect = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if w_orig < 5 or h_orig < 5:
            return fallback_rect

        try:
            # Pad crop to avoid artificial edge detections on crop boundaries
            pad = 15
            x1_pad = max(0, x1 - pad)
            y1_pad = max(0, y1 - pad)
            x2_pad = min(img_w, x2 + pad)
            y2_pad = min(img_h, y2 + pad)

            crop_padded = image[y1_pad:y2_pad, x1_pad:x2_pad]
            gray = cv2.cvtColor(crop_padded, cv2.COLOR_BGR2GRAY)

            # Apply bilateral filter to smooth noise while keeping crisp damage details
            blurred = cv2.bilateralFilter(gray, 9, 75, 75)

            # 1. Grayscale adaptive thresholding for shading
            thresh_adaptive = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 15, 3
            )

            # 2. Canny edge detection
            edges = cv2.Canny(blurred, 30, 150)

            # Combine methods
            combined = cv2.bitwise_or(thresh_adaptive, edges)

            # Apply morphological closing to bridge gaps
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed_padded = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

            # Crop back to the original bounding box size
            y_start = y1 - y1_pad
            y_end = y2 - y1_pad
            x_start = x1 - x1_pad
            x_end = x2 - x1_pad
            closed = closed_padded[y_start:y_end, x_start:x_end]

            # Find contours inside original crop
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Scale edge tolerance to filter out points close to original crop boundaries
            edge_tol = max(2, min(10, int(w_orig * 0.03), int(h_orig * 0.03)))

            all_pts = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 30:  # Skip tiny noise points
                    continue

                # Exclude individual points that are on or near the crop boundaries
                for pt in cnt.reshape(-1, 2):
                    px, py = pt
                    if px < edge_tol or py < edge_tol or px > (w_orig - edge_tol) or py > (h_orig - edge_tol):
                        continue
                    all_pts.append((px, py))

            if len(all_pts) >= 6:
                # Compute convex hull of the accumulated damage points
                hull = cv2.convexHull(np.array(all_pts, dtype=np.int32))

                # Simplify to a clean polygon
                epsilon = 0.012 * cv2.arcLength(hull, True)
                approx = cv2.approxPolyDP(hull, epsilon, True)

                if len(approx) >= 3:
                    # Verify the hull is reasonable in size (at least 4% of bounding box)
                    hull_area = cv2.contourArea(approx)
                    if hull_area >= (w_orig * h_orig * 0.04):
                        polygon_img = []
                        for pt in approx:
                            px = int(pt[0][0] + x1)
                            py = int(pt[0][1] + y1)
                            polygon_img.append((px, py))
                        return polygon_img
        except Exception as e:
            logger.warning(f"[M4] Refined contour extraction failed: {e}")

        # Fallback: Generate a smooth, premium organic ellipse/oval polygon inside the bbox
        try:
            polygon_img = []
            num_points = 16
            center_x = x1 + w_orig / 2.0
            center_y = y1 + h_orig / 2.0
            rx = w_orig / 2.0 * 0.9  # slightly inset to fit inside the bbox border
            ry = h_orig / 2.0 * 0.9

            for i in range(num_points):
                angle = i * (2.0 * np.pi / num_points)
                px = int(center_x + rx * np.cos(angle))
                py = int(center_y + ry * np.sin(angle))
                polygon_img.append((px, py))
            return polygon_img
        except Exception:
            return fallback_rect


    # ── Heuristic fallback ──────────────────────────────────────────────────

    def _analyze_heuristic(self, image: np.ndarray) -> List[Dict]:
        """Last-resort: simple edge/color-based damage detection."""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Edge detection for crack/glass damage
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        damages = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < h * w * 0.002 or area > h * w * 0.3:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # Simplify contour to polygon
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            polygon = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]

            if len(polygon) < 3:
                continue

            damages.append({
                "damage_type": "scratch",
                "damage_class": "scratch",
                "raw_damage_class": "scratch",
                "confidence": 0.35,
                "bounding_box": [x, y, x + bw, y + bh],
                "polygon": polygon,
                "mask_area_px": int(area),
                "severity_score": 0.2,
                "part_name": "unknown",
            })

        return damages[:10]  # Limit heuristic detections

    # ── Polygon extraction ──────────────────────────────────────────────────

    def _mask_to_polygon(self, mask: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """Convert binary mask to polygon via contour finding."""
        mask_uint8 = (mask > 0.5).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        # Use largest contour
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 10:
            return None

        # Simplify to polygon
        epsilon = 0.01 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)
        polygon = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
        return polygon if len(polygon) >= 3 else None

    def _normalize_polygon(self, poly) -> Optional[List[Tuple[int, int]]]:
        """Convert polygons from M3/M4 formats (nested or flat lists) to a clean List[Tuple[int, int]]."""
        if not poly:
            return None
        try:
            # Handle nested list: [[ [x1, y1], [x2, y2], ... ]]
            if len(poly) > 0:
                first = poly[0]
                if isinstance(first, list) and len(first) > 0 and isinstance(first[0], list):
                    poly = first

            normalized = []
            for pt in poly:
                if len(pt) >= 2:
                    normalized.append((int(pt[0]), int(pt[1])))
            return normalized if len(normalized) >= 3 else None
        except Exception as e:
            logger.warning(f"[M4] Failed to normalize polygon: {e}")
            return None

    # ── Part assignment ─────────────────────────────────────────────────────

    def _assign_parts_to_damages(
        self,
        damages: List[Dict],
        parts: List[Dict],
        img_shape: Optional[Tuple[int, int]] = None,
    ) -> List[Dict]:
        """Associate each damage with the nearest vehicle part from M3 and clip damage mask to part mask."""
        if not parts:
            for damage in damages:
                raw_cls = damage.get("raw_damage_class")
                if raw_cls and raw_cls in IMPLIED_PART_CAT:
                    damage["part_name"] = IMPLIED_PART_CAT[raw_cls]
                else:
                    damage["part_name"] = "vehicle_body"
            return damages

        h, w = img_shape if img_shape is not None else (None, None)
        for damage in damages:
            raw_cls = damage.get("raw_damage_class")
            pb = damage.get("bounding_box", [])
            dmg_center = None
            if pb and len(pb) >= 4:
                dmg_center = ((pb[0] + pb[2]) // 2, (pb[1] + pb[3]) // 2)
            if dmg_center is None:
                continue

            implied_cat = IMPLIED_PART_CAT.get(raw_cls) if raw_cls else None

            candidates = []
            has_implied_match = False
            if implied_cat:
                for part in parts:
                    p_name = part.get("name", "").lower()
                    match = False
                    if implied_cat == "door" and "door" in p_name:
                        match = True
                    elif implied_cat == "fender" and "fender" in p_name:
                        match = True
                    elif implied_cat == "headlight" and "headlight" in p_name:
                        match = True
                    elif implied_cat == "taillight" and "taillight" in p_name:
                        match = True
                    elif implied_cat == "mirror" and "mirror" in p_name:
                        match = True
                    elif implied_cat == "windshield" and "windshield" in p_name:
                        match = True
                    elif implied_cat == "rear_window" and "rear_window" in p_name:
                        match = True
                    elif implied_cat == "hood" and "hood" in p_name:
                        match = True
                    elif implied_cat == "trunk" and "trunk" in p_name:
                        match = True
                    elif implied_cat == "front_bumper" and "front_bumper" in p_name:
                        match = True
                    elif implied_cat == "rear_bumper" and "rear_bumper" in p_name:
                        match = True
                    elif implied_cat == "roof" and "roof" in p_name:
                        match = True

                    if match:
                        candidates.append(part)

                if candidates:
                    has_implied_match = True

            # If we have an implied part but M3 missed it entirely, assign it directly
            if implied_cat and not has_implied_match:
                damage["part_name"] = implied_cat
                continue

            # If no implied category, filter by semantic compatibility
            if not candidates:
                dmg_class = damage.get("damage_class")
                for part in parts:
                    p_name = part.get("name", "").lower()
                    compatible = True

                    if dmg_class in ["dent", "paint-damage", "surface-damage"]:
                        if p_name in GLASS_PARTS or "wheel" in p_name or "mirror" in p_name or "light" in p_name:
                            compatible = False
                    elif dmg_class == "windscreen-damage":
                        if p_name not in GLASS_PARTS:
                            compatible = False

                    if compatible:
                        candidates.append(part)

            # If no compatible parts detected, use all parts as fallback
            if not candidates:
                candidates = parts

            # Prefer real vehicle parts: a damage class must never win the
            # attribution contest just because M3 drew it over the same pixels.
            real_parts = [
                p for p in candidates if str(p.get("name", "")) not in DAMAGE_CLASS_LABELS
            ]
            if real_parts:
                candidates = real_parts

            best_part = None
            best_part_poly = None
            best_overlap = -1.0

            for part in candidates:
                part_name = part.get("name", "")
                part_polygon = part.get("polygon")

                part_poly_norm = self._normalize_polygon(part_polygon)
                if part_poly_norm and len(part_poly_norm) >= 3:
                    pts = np.array(part_poly_norm, dtype=np.int32)
                    inside = cv2.pointPolygonTest(pts, (float(dmg_center[0]), float(dmg_center[1])), False)
                    if inside >= 0:
                        overlap = self._compute_overlap(damage.get("bounding_box", []), part.get("bounding_box", []))
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_part = part_name
                            best_part_poly = part_polygon
                else:
                    overlap = self._compute_overlap(damage.get("bounding_box", []), part.get("bounding_box", []))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_part = part_name
                        best_part_poly = None

            if best_part is None:
                min_dist = float("inf")
                best_part_candidate = None
                best_part_poly_candidate = None
                dmg_bbox = damage.get("bounding_box", [])

                for part in candidates:
                    part_bbox = part.get("bounding_box", [])
                    overlap = self._compute_overlap(dmg_bbox, part_bbox)

                    pc = part.get("center")
                    if pc is None and part_bbox and len(part_bbox) >= 4:
                        pc = ((part_bbox[0] + part_bbox[2]) // 2, (part_bbox[1] + part_bbox[3]) // 2)

                    if pc is None:
                        continue

                    dist = ((dmg_center[0] - pc[0]) ** 2 + (dmg_center[1] - pc[1]) ** 2) ** 0.5

                    # Proximity filter: only associate if they overlap or are within 250px
                    if overlap > 0 or dist < 250:
                        if dist < min_dist:
                            min_dist = dist
                            best_part_candidate = part.get("name")
                            best_part_poly_candidate = part.get("polygon")

                best_part = best_part_candidate
                best_part_poly = best_part_poly_candidate

            if best_part:
                dmg_class = damage.get("damage_class")
                # Enforce compatibility check even on best selected part
                if dmg_class in ["dent", "paint-damage", "surface-damage"] and best_part in GLASS_PARTS:
                    best_part = implied_cat or "door"
                    best_part_poly = None
                elif dmg_class == "windscreen-damage" and best_part not in GLASS_PARTS:
                    best_part = implied_cat or "windshield"
                    best_part_poly = None
                # Last line of defence: if every candidate carried a damage
                # label, publish the part the damage class implies instead.
                if best_part in DAMAGE_CLASS_LABELS:
                    best_part = implied_cat or "vehicle_body"
                    best_part_poly = None
                damage["part_name"] = best_part
            else:
                damage["part_name"] = implied_cat or "vehicle_body"
                best_part_poly = None

            # Perform polygon intersection clipping if shape is known
            if h is not None and w is not None and best_part_poly:
                best_part_poly_norm = self._normalize_polygon(best_part_poly)
                if best_part_poly_norm and len(best_part_poly_norm) >= 3:
                    dmg_poly = damage.get("polygon")
                    if dmg_poly and len(dmg_poly) >= 3:
                        clipped_poly = self._intersect_polygons(dmg_poly, best_part_poly_norm, h, w)
                        if clipped_poly and len(clipped_poly) >= 3:
                            damage["polygon"] = clipped_poly
                            # Re-calculate bounding box from clipped polygon
                            xs = [pt[0] for pt in clipped_poly]
                            ys = [pt[1] for pt in clipped_poly]
                            damage["bounding_box"] = [min(xs), min(ys), max(xs), max(ys)]
                            # Re-calculate mask area
                            damage["mask_area_px"] = int(cv2.contourArea(np.array(clipped_poly, dtype=np.int32)))

        return damages

    def _intersect_polygons(self, dmg_poly, part_poly, h, w) -> Optional[List[Tuple[int, int]]]:
        """Intersects two polygons using binary mask operations."""
        try:
            dmg_poly_norm = self._normalize_polygon(dmg_poly)
            part_poly_norm = self._normalize_polygon(part_poly)
            if not dmg_poly_norm or not part_poly_norm:
                return None

            # Create binary masks
            mask_dmg = np.zeros((h, w), dtype=np.uint8)
            mask_part = np.zeros((h, w), dtype=np.uint8)

            # Draw polygons (clipped to image boundaries to prevent cv2 out-of-bounds error)
            pts_dmg = np.array(dmg_poly_norm, dtype=np.int32).reshape((-1, 1, 2))
            pts_part = np.array(part_poly_norm, dtype=np.int32).reshape((-1, 1, 2))

            pts_dmg = np.clip(pts_dmg, 0, [w - 1, h - 1])
            pts_part = np.clip(pts_part, 0, [w - 1, h - 1])

            cv2.fillPoly(mask_dmg, [pts_dmg], 255)
            cv2.fillPoly(mask_part, [pts_part], 255)

            # Intersect
            mask_intersect = cv2.bitwise_and(mask_dmg, mask_part)

            # Extract contours
            contours, _ = cv2.findContours(
                mask_intersect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return None

            # Use largest contour
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) < 5:
                return None

            # Simplify contour
            epsilon = 0.005 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)

            poly = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
            return poly if len(poly) >= 3 else None
        except Exception as e:
            logger.warning(f"[M4] Polygon intersection failed: {e}")
            return None


    def _bbox_center(self, bbox):
        if not bbox or len(bbox) < 4:
            return None
        return ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

    def _compute_overlap(self, bbox1, bbox2) -> float:
        """Compute IoU between two bboxes."""
        if not bbox1 or not bbox2 or len(bbox1) < 4 or len(bbox2) < 4:
            return 0.0
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    def _closest_part_by_distance(self, center, parts) -> str:
        """Find the closest part by center-to-center distance."""
        min_dist = float("inf")
        closest = "unknown"
        for part in parts:
            pc = part.get("center")
            if pc is None:
                pb = part.get("bounding_box", [])
                if pb and len(pb) >= 4:
                    pc = ((pb[0] + pb[2]) // 2, (pb[1] + pb[3]) // 2)
            if pc is None:
                continue
            dist = ((center[0] - pc[0]) ** 2 + (center[1] - pc[1]) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
                closest = part.get("name", "unknown")
        return closest

    # ── Severity computation ────────────────────────────────────────────────

    def _compute_overall_severity_enhanced(
        self, damages: List[Dict], image: np.ndarray
    ) -> Dict[str, Any]:
        """Compute overall damage severity from all detected damages."""
        if not damages:
            return {
                "severity_level": "none",
                "severity_score": 0.0,
                "total_damages": 0,
            }

        scores = [d.get("severity_score", 0) for d in damages]
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)

        # Weighted combination: max damage matters most
        overall = 0.6 * max_score + 0.3 * avg_score + 0.1 * min(1.0, len(damages) / 5)

        if overall >= 0.75:
            level = "severe"
        elif overall >= 0.50:
            level = "moderate"
        elif overall >= 0.25:
            level = "minor"
        else:
            level = "negligible"

        # Check for critical damage types
        critical_types = {"replacement_required", "complete_damage", "glass_break"}
        has_critical = any(d.get("damage_type") in critical_types for d in damages)

        return {
            "severity_level": level,
            "severity_score": round(overall, 3),
            "total_damages": len(damages),
            "has_critical_damage": has_critical,
            "max_damage_score": round(max_score, 3),
            "avg_damage_score": round(avg_score, 3),
            "total_area_percentage": round(sum(d.get("area_percentage", 0) for d in damages), 2),
            "damage_breakdown": self._count_classes(damages),
        }

    # ── Utilities ───────────────────────────────────────────────────────────

    def _validate_area(self, damage: Dict, img_area: int) -> bool:
        """Reject detections that are too small or too large."""
        area = damage.get("mask_area_px", 0)
        ratio = area / img_area if img_area > 0 else 0
        return self.MIN_MASK_AREA_RATIO <= ratio <= self.MAX_MASK_AREA_RATIO

    def _count_classes(self, damages: List[Dict]) -> Dict[str, int]:
        counts = {}
        for d in damages:
            cls = d.get("damage_class", "unknown")
            counts[cls] = counts.get(cls, 0) + 1
        return counts

    def _calculate_iou(self, boxA: List[int], boxB: List[int]) -> float:
        """Calculate Intersection-over-Union (IoU) of two bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        if boxAArea + boxBArea - interArea == 0:
            return 0.0

        return interArea / float(boxAArea + boxBArea - interArea)

    def _merge_damages(self, seg_damages: List[Dict], det_damages: List[Dict]) -> List[Dict]:
        """
        Merge segmentation damages and detection damages.
        - If a seg box and det box overlap significantly (IoU >= 0.35):
          - Merge them: keep the seg polygon/mask, but use the higher confidence class/details.
        - If a det box has no match, keep it as a box-based damage.
        - If a seg box has no match, keep it as a polygon-based damage.
        """
        if not seg_damages:
            return det_damages
        if not det_damages:
            return seg_damages

        merged = []
        matched_det_indices = set()

        for seg_dmg in seg_damages:
            best_iou = 0.0
            best_det_idx = -1
            seg_bbox = seg_dmg["bounding_box"]

            for idx, det_dmg in enumerate(det_damages):
                if idx in matched_det_indices:
                    continue
                det_bbox = det_dmg["bounding_box"]
                iou = self._calculate_iou(seg_bbox, det_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = idx

            # If there is a significant overlap, merge them
            if best_iou >= 0.35:
                matched_det_indices.add(best_det_idx)
                det_dmg = det_damages[best_det_idx]

                # Keep seg polygon and mask area
                merged_dmg = seg_dmg.copy()

                # If detection model is more confident, or if the seg model predicted a generic class and det model predicted a specific class
                if det_dmg["confidence"] > seg_dmg["confidence"]:
                    merged_dmg["damage_type"] = det_dmg["damage_type"]
                    merged_dmg["damage_class"] = det_dmg["damage_class"]
                    merged_dmg["raw_damage_class"] = det_dmg["raw_damage_class"]
                    merged_dmg["confidence"] = det_dmg["confidence"]
                    # Recalculate severity score
                    cls_name = det_dmg["damage_class"]
                    merged_dmg["severity_score"] = DAMAGE_SEVERITY.get(cls_name, 0.5) * det_dmg["confidence"]

                merged.append(merged_dmg)
            else:
                merged.append(seg_dmg)

        # Add remaining un-matched detection boxes
        for idx, det_dmg in enumerate(det_damages):
            if idx not in matched_det_indices:
                merged.append(det_dmg.copy())

        # Apply NMS on merged detections to eliminate duplicate overlapping boxes
        final_damages = []
        sorted_damages = sorted(merged, key=lambda d: d.get("confidence", 0), reverse=True)

        for d in sorted_damages:
            box_a = d["bounding_box"]
            overlap_found = False
            for keep in final_damages:
                box_b = keep["bounding_box"]
                iou = self._calculate_iou(box_a, box_b)
                if iou >= 0.35:
                    overlap_found = True
                    break
            if not overlap_found:
                final_damages.append(d)

        return final_damages

    def _map_14class_to_7class(self, raw_name: str) -> Optional[str]:
        """Map 14-class pretrained model names to 7-class canonical names."""
        mapping = {
            "Front-windscreen-damage":  "windscreen-damage",
            "Rear-windscreen-Damage":   "windscreen-damage",
            "Headlight-damage":         "broken-part",
            "Taillight-Damage":         "broken-part",
            "Sidemirror-Damage":        "broken-part",
            "Signlight-Damage":         "broken-part",
            "RunningBoard-Damage":      "dent",
            "bonnet-dent":              "dent",
            "boot-dent":                "dent",
            "doorouter-dent":           "dent",
            "fender-dent":              "dent",
            "front-bumper-dent":        "dent",
            "quaterpanel-dent":         "dent",
            "rear-bumper-dent":         "dent",
            "roof-dent":                "dent",
            "medium-Bodypanel-Dent":    "dent",
            "pillar-dent":              "dent",
            "Major-Rear-Bumper-Dent":   "major-damage",
            "doorouter-scratch":        "scratch",
            "front-bumper-scratch":     "scratch",
            "rear-bumper-scratch":      "scratch",
            "scratch":                  "scratch",
            "Scratch":                  "scratch",
            "Dent":                     "dent",
            "Cracked":                  "windscreen-damage",
            "glass-broken":             "windscreen-damage",
            "glass-large-crack":        "windscreen-damage",
            "glass-small-crack":        "windscreen-damage",
            "glass-spider-crack":       "windscreen-damage",
            "Broken part":              "broken-part",
            "Missing part":             "broken-part",
            "Damage":                   "major-damage",
            "smash":                    "major-damage",
            "dislocation":              "major-damage",
            "deformation":              "major-damage",
            "paint-chip":               "paint-damage",
            "paint-trace":              "paint-damage",
            "rust":                     "paint-damage",
            "spot":                     "paint-damage",
            "rubber-puncture":          "paint-damage",
            "Corrosion":                "paint-damage",
            "Flaking":                  "paint-damage",
            "Paint chip":               "paint-damage",
        }
        return mapping.get(raw_name)
