import sys
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw

# Add backend to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from app.api.modules import _run_m1

# Create a fake image that has "artifacts" (like text) so ELA lights up
img = Image.new('RGB', (400, 400), color = (73, 109, 137))
d = ImageDraw.Draw(img)
d.text((10,10), "Fake Damage Spliced", fill=(255,255,0))

img_path = 'fake_car_test.jpg'
img.save(img_path, "JPEG", quality=95)

with open(img_path, 'rb') as f:
    data = f.read()

res = _run_m1(data)
print("Keys present in output:")
for k in res.keys():
    print(k, type(res[k]))

print("\nFraud Info:")
print(f"Score: {res['fraud_score']}")
print(f"Type: {res['fraud_type']}")
print(f"Method: {res['method']}")
print(f"EXIF Valid: {res['exif_valid']}")
print(f"EXIF Anomalies: {res['exif_anomalies']}")
print(f"ELA B64 len: {len(res['ela_image_b64'])}")
