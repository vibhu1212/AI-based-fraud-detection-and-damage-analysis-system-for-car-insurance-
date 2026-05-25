import cv2
import sys
import logging

logging.basicConfig(level=logging.DEBUG)

sys.path.append("/home/kartikay/Desktop/car detection/backend")

from app.services.pii_masker import redact

img_path = "/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320/IMG-20260127-WA0054.jpg"
image = cv2.imread(img_path)

res, meta = redact(image, enable_damage_awareness=True)
print(f"\nMetadata: {meta}")
