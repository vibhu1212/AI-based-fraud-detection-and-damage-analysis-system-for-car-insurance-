import requests
r = requests.get("https://huggingface.co/api/models/morsetechlab/yolov11-license-plate-detection/tree/main")
if r.status_code == 200:
    for f in r.json():
        print(f['path'])
else:
    print(r.status_code)
