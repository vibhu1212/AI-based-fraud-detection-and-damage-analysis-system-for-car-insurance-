import io
import logging
from typing import Any, Dict
from PIL import Image, ExifTags

logger = logging.getLogger(__name__)

class ExifAnalyzer:
    """
    Extracts and analyzes EXIF metadata from images to detect fraud.
    Looks for signs of digital tampering, missing GPS, or software signatures.
    """

    # Signatures of common photo editing software
    SUSPICIOUS_SOFTWARE = ["Adobe Photoshop", "GIMP", "Canva", "Pixlr", "Lightroom"]

    def analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Analyze image bytes for EXIF anomalies.
        Missing EXIF is treated as weak evidence quality rather than fraud by
        itself because re-shared images often have metadata stripped.
        """
        anomalies = []
        warnings = []
        # Return derived presence indicators only. Raw EXIF can contain capture
        # timestamps, GPS coordinates, device serials, and maker notes.
        metadata = {}
        signals = {
            "has_exif": False,
            "metadata_stripped": False,
            "datetime_present": False,
            "gps_present": False,
            "software": "",
            "edited_with_software": False,
            "parse_error": False,
        }
        is_valid = True

        try:
            img = Image.open(io.BytesIO(image_bytes))

            # Check for EXIF data
            raw_exif = img.getexif()
            if not raw_exif:
                signals["metadata_stripped"] = True
                warnings.append(
                    "No EXIF metadata found. This is common after messaging-app compression or screenshots."
                )
                return {
                    "is_valid": is_valid,
                    "anomalies": anomalies,
                    "warnings": warnings,
                    "metadata": metadata,
                    "signals": signals,
                }
            signals["has_exif"] = True
            raw_metadata = {}
            # Decode EXIF
            for tag_id, value in raw_exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                # Ensure value is serializable
                if isinstance(value, bytes):
                    try:
                        value = value.decode('utf-8', errors='ignore').strip('\x00')
                    except Exception:
                        value = "Binary Data"
                raw_metadata[str(tag)] = str(value)

            # Analysis 1: Suspicious Software Traces
            software = raw_metadata.get("Software", "")
            signals["software"] = bool(software)
            if software:
                for suspicious in self.SUSPICIOUS_SOFTWARE:
                    if suspicious.lower() in software.lower():
                        anomalies.append("EXIF software tag matches a known image-editing tool; this indicator requires manual review.")
                        is_valid = False
                        signals["edited_with_software"] = True
                        break

            # Analysis 2: Missing DateTime
            if "DateTime" in raw_metadata or "DateTimeOriginal" in raw_metadata:
                signals["datetime_present"] = True
            else:
                warnings.append("EXIF timestamp is missing.")

            # Analysis 3: Missing GPS
            # Note: PIL stores GPS data in a sub-IFD, this is a basic check for the GPS dictionary pointer
            if 34853 not in raw_exif: # 34853 is the tag for GPSInfo
                warnings.append("GPS location metadata is missing.")
            else:
                metadata["HasGPS"] = "True"
                signals["gps_present"] = True

            metadata = {
                "EXIF data": "present",
                "Capture timestamp": "present" if signals["datetime_present"] else "not found",
                "GPS coordinates": "present" if signals["gps_present"] else "not found",
                "Software tag": "present" if signals["software"] else "not found",
            }

        except Exception as e:
            logger.warning(f"EXIF extraction error: {e}")
            anomalies.append(f"Failed to parse image EXIF data: {e}")
            signals["parse_error"] = True
            is_valid = False

        return {
            "is_valid": is_valid,
            "anomalies": anomalies,
            "warnings": warnings,
            "metadata": metadata,
            "signals": signals,
        }
