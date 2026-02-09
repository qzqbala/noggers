import os
import csv
import random

DATASET_ROOT = "vision/data/raw/plant-disease-detection"
OUT_CSV = "vision/data/splits/train.csv"

rows = []

for class_name in os.listdir(DATASET_ROOT):
    class_path = os.path.join(DATASET_ROOT, class_name)
    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    for img in images[:5]:  # 🔥 берём только 5 на класс
        rel_path = f"{class_name}/{img}"
        rows.append([rel_path, class_name])

print("Collected samples:", len(rows))

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "disease"])
    writer.writerows(rows)

print("CSV saved to:", OUT_CSV)
