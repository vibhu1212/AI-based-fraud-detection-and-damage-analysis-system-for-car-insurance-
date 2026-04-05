import io
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

class ELAGenerator:
    """
    Generates Error Level Analysis (ELA) maps and calculates heuristic tampering scores.
    Differing compression artifacts (from photo splicing) will glow brightly in the ELA map.
    """
    
    def __init__(self, quality: int = 90, scale: float = 10.0):
        self.quality = quality
        self.scale = scale

    def generate_ela(self, image: np.ndarray) -> np.ndarray:
        """
        Generate an ELA map from an OpenCV image/NumPy array.
        Returns a scaled BGR image representing compression differences.
        """
        # Convert BGR (OpenCV) to RGB (PIL)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)

        # Re-save the image at known quality
        buffer = io.BytesIO()
        pil_img.save(buffer, "JPEG", quality=self.quality)
        buffer.seek(0)
        resaved = Image.open(buffer)

        # Calculate absolute difference
        ela_img = ImageChops.difference(pil_img, resaved)

        # Get extremities to calculate scale if auto-scaling
        extrema = ela_img.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        
        if max_diff == 0:
            scale_factor = 1.0
        else:
            scale_factor = 255.0 / max_diff

        # Enhance brightness (scale differences to be visible)
        enhancer = ImageEnhance.Brightness(ela_img)
        ela_img = enhancer.enhance(self.scale) # use fixed scale or dynamic

        # Convert back to BGR for OpenCV
        ela_cv = cv2.cvtColor(np.array(ela_img), cv2.COLOR_RGB2BGR)
        return ela_cv

    def calculate_tamper_score(self, ela_image: np.ndarray) -> float:
        """
        Calculates a heuristic tamper score based on the ELA intensity profile.
        A very uniform ELA map has low standard deviation. Spikes/hotspots increase intensity variance.
        """
        # Convert to grayscale for simplicity
        gray = cv2.cvtColor(ela_image, cv2.COLOR_BGR2GRAY)
        
        # Calculate standard deviation and max
        _, std_dev = cv2.meanStdDev(gray)
        max_val = float(np.max(gray))
        
        std_val = float(std_dev[0][0])
        
        # Heuristic scoring: High variance + High max value = Likely tampered
        score = (std_val * 0.5 + max_val * 0.5) / 255.0
        
        # Clip between 0 and 1
        return min(max(score * 1.5, 0.0), 1.0)
