#!/usr/bin/env python
"""
Initialize PaddleOCR by pre-downloading all required models.

This prevents the first-request delay when PaddleOCR is used in the pipeline.
Run this after installing paddleocr/paddlepaddle dependencies.
"""
import sys

def init_paddleocr_models():
    """Pre-download PaddleOCR models so first real request is fast."""
    print("  Importing PaddleOCR...")
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        print("  ✗ PaddleOCR not installed. Install with: pip install paddleocr==2.8.1 paddlepaddle==2.6.2")
        sys.exit(1)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print("  Downloading PaddleOCR models (this happens once)...")
        PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

    print("  ✓ PaddleOCR models initialized successfully")


if __name__ == "__main__":
    init_paddleocr_models()
