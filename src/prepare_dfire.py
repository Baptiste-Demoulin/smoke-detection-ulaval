import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = "data/raw/dfire_full"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
LABELS_DIR = os.path.join(RAW_DIR, "labels")
OUTPUT_CSV = "data/metadata.csv"

SMOKE_CLASS_ID = "0"  # Vérifiez le README de D-Fire pour la correspondance exacte

records = []

# Parcourt toutes les images
image_paths = glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) + glob.glob(os.path.join(IMAGES_DIR, "*.png"))

for img_path in image_paths:
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(LABELS_DIR, f"{base_name}.txt")
    
    has_smoke = 0
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0 and parts[0] == SMOKE_CLASS_ID:
                    has_smoke = 1
                    break
    
    records.append({"image_path": img_path, "label": has_smoke})

df = pd.DataFrame(records)

# Découpage stratifié en train / val / test (70% / 15% / 15%)
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

final_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
final_df.to_csv(OUTPUT_CSV, index=False)

print(f"Index généré avec succès dans {OUTPUT_CSV}")
print(final_df.groupby(["split", "label"]).size())