import io
import logging
from typing import Dict, List, Tuple
from PIL import Image, ExifTags

logger = logging.getLogger(__name__)

class ExifAnalyzer:
    """
    Extracts and analyzes EXIF metadata from images to detect fraud.
    Looks for signs of digital tampering, missing GPS, or software signatures.
    """
    
    # Signatures of common photo editing software
    SUSPICIOUS_SOFTWARE = ["Adobe Photoshop", "GIMP", "Canva", "Pixlr", "Lightroom"]

    def analyze(self, image_bytes: bytes) -> Tuple[bool, List[str], Dict[str, str]]:
        """
        Analyze image bytes for EXIF anomalies.
        Returns:
            is_valid (bool): False if tampering software is detected.
            anomalies (List[str]): List of warning strings.
            metadata (Dict): Extracted human-readable metadata.
        """
        anomalies = []
        metadata = {}
        is_valid = True
        
        try:
            img = Image.open(io.BytesIO(image_bytes))
            
            # Check for EXIF data
            raw_exif = img.getexif()
            if not raw_exif:
                anomalies.append("No EXIF metadata found. Image might be compressed, stripped, or generated.")
                return is_valid, anomalies, metadata
                
            # Decode EXIF
            for tag_id, value in raw_exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                # Ensure value is serializable
                if isinstance(value, bytes):
                    try:
                        value = value.decode('utf-8', errors='ignore').strip('\x00')
                    except Exception:
                        value = "Binary Data"
                metadata[str(tag)] = str(value)
                
            # Analysis 1: Suspicious Software Traces
            software = metadata.get("Software", "")
            if software:
                for suspicious in self.SUSPICIOUS_SOFTWARE:
                    if suspicious.lower() in software.lower():
                        anomalies.append(f"Image edited with visual editing tool: {software}")
                        is_valid = False
            
            # Analysis 2: Missing DateTime
            if "DateTime" in metadata or "DateTimeOriginal" in metadata:
                dt = metadata.get("DateTimeOriginal", metadata.get("DateTime"))
                metadata["ParsedDate"] = dt
            else:
                anomalies.append("Missing DateTimeOriginal tag.")
                
            # Analysis 3: Missing GPS
            # Note: PIL stores GPS data in a sub-IFD, this is a basic check for the GPS dictionary pointer
            if 34853 not in raw_exif: # 34853 is the tag for GPSInfo
                anomalies.append("No GPS Location metadata found.")
            else:
                metadata["HasGPS"] = "True"
                
        except Exception as e:
            logger.warning(f"EXIF extraction error: {e}")
            anomalies.append(f"Failed to parse image EXIF data: {e}")
            
        return is_valid, anomalies, metadata
