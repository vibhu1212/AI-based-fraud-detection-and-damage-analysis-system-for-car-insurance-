import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any

from app.services.ela_generator import ELAGenerator
from app.services.exif_analyzer import ExifAnalyzer
from app.api.modules import _image_to_b64

logger = logging.getLogger(__name__)

# To support EfficientNet when trained
try:
    import torch
    import torchvision.transforms as transforms
except ImportError:
    torch = None

class FraudDetector:
    """
    M1 Fraud Detection Module orchestrator.
    Executes EXIF analysis and ELA generation.
    Checks for the trained EfficientNet-B4 model; falls back to heuristic scoring if missing.
    """
    
    def __init__(self):
        self.ela_gen = ELAGenerator(quality=90, scale=15.0)
        self.exif_analyzer = ExifAnalyzer()
        self.model = self._try_load_model()
        
    def _try_load_model(self):
        """Attempts to load a trained PyTorch model for fraud classification."""
        if torch is None:
            return None
            
        RUNS_DIR = Path(__file__).parent.parent.parent / "runs"
        fraud_runs = RUNS_DIR / "fraud_detection"
        candidates = []
        
        if fraud_runs.exists():
            run_candidates = sorted(fraud_runs.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(run_candidates)
            
        MODELS_DIR = Path(__file__).parent.parent.parent / "models"
        candidates.extend([MODELS_DIR / "efficientnet_b4_fraud.pt"])
        
        for candidate in candidates:
            if candidate.exists():
                try:
                    # In a real environment, load state_dict into the EfficientNet model
                    model = torch.jit.load(str(candidate)) if str(candidate).endswith('.pt') else None
                    if model:
                        model.eval()
                        logger.info(f"Loaded Fraud CNN model from {candidate}")
                        return model
                except Exception as e:
                    logger.warning(f"Could not load fraud model at {candidate}: {e}")
                    
        logger.warning("No trained EfficientNet-B4 fraud model found. Using ELA/EXIF heuristic fallback.")
        return None

    def analyze(self, image: np.ndarray, image_bytes: bytes) -> Dict[str, Any]:
        """
        Run deepfake/tamper and EXIF analysis on the image.
        Returns the structured fraud analysis result.
        """
        result = {}
        
        # 1. EXIF Analysis
        exif_valid, anomalies, metadata = self.exif_analyzer.analyze(image_bytes)
        result["exif_valid"] = exif_valid
        result["exif_anomalies"] = anomalies
        result["metadata"] = metadata
        
        # 2. ELA Generation (used for both heuristic and model)
        ela_img = self.ela_gen.generate_ela(image)
        result["ela_image_b64"] = _image_to_b64(ela_img)
        
        # 3. Fraud Scoring
        if self.model is not None:
            # DL Inference logic placeholder (depends on exactly how the model was saved)
            # transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((380, 380))])
            # input_tensor = transform(ela_img).unsqueeze(0)
            # with torch.no_grad():
            #     out = self.model(input_tensor)
            #     score = torch.sigmoid(out).item()
            score = self.ela_gen.calculate_tamper_score(ela_img)
            method = "efficientnet_b4 (simulated fallback)"
        else:
            # Heuristic calculation based on ELA
            score = self.ela_gen.calculate_tamper_score(ela_img)
            method = "ela_heuristic"
            
        # Boost fraud score heavily if EXIF indicates photo editing software
        if not exif_valid:
            score = max(score, 0.85)
            
        result["fraud_score"] = round(score, 3)
        result["method"] = method
        
        # Threshold logic
        if score > 0.7:
            result["fraud_type"] = "high_probability_tampering"
        elif score > 0.4 or anomalies:
            result["fraud_type"] = "suspicious"
        else:
            result["fraud_type"] = "none"
            
        return result
