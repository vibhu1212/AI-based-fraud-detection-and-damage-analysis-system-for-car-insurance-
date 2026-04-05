import requests

queries = ["license plate", "number plate", "anpr", "alpr"]
seen = set()

for q in queries:
    r = requests.get(f"https://huggingface.co/api/models?search={q}&limit=50")
    if r.status_code == 200:
        for model in r.json():
            if model['id'] not in seen:
                if 'yolov8' in model['id'].lower() or 'yolo' in model['id'].lower():
                    print(f"- {model['id']} (Downloads/month: {model.get('downloads', 0)})")
                seen.add(model['id'])
