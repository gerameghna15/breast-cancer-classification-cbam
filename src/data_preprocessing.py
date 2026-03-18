import zipfile
import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

zip_path = os.path.join(BASE_DIR, "data", "archive.zip")
extract_path = os.path.join(BASE_DIR, "data", "raw")


# ===============================
# 2. LOAD IMAGE PATHS + LABELS
# ===============================
def load_data(base_dir):
    img_paths, labels = [], []

    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith(".png"):
                path = os.path.join(root, f)
                img_paths.append(path)
                labels.append(0 if "benign" in root.lower() else 1)

    return np.array(img_paths), np.array(labels)

# ===============================
# 3. PREPROCESS
# ===============================
IMG_SIZE = 224

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img

# ===============================
# 4. MAGNIFICATION EXTRACTION
# ===============================
def get_magnification(path):
    p = path.lower()
    if "40x" in p:
        return "40X"
    elif "100x" in p:
        return "100X"
    elif "200x" in p:
        return "200X"
    elif "400x" in p:
        return "400X"
    else:
        raise ValueError(f"Magnification not found in path: {path}")

# ===============================
# 5. CREATE SPLITS
# ===============================
def create_splits(base_dir, save_base=os.path.join(BASE_DIR, "data", "processed")):
    img_paths, labels = load_data(base_dir)

    images = np.array([preprocess_image(p) for p in img_paths])
    mag_labels = np.array([get_magnification(p) for p in img_paths])

    X_temp, X_test, y_temp, y_test, mag_temp, mag_test = train_test_split(
        images, labels, mag_labels, test_size=0.15, stratify=labels, random_state=42
    )

    X_train, X_val, y_train, y_val, mag_train, mag_val = train_test_split(
        X_temp, y_temp, mag_temp, test_size=0.1765, stratify=y_temp, random_state=42
    )

    def save_split(split_name, X, y, mags):
        for mag in ["40X", "100X", "200X", "400X"]:
            for cls in ["0", "1"]:
                os.makedirs(os.path.join(save_base, split_name, mag, cls), exist_ok=True)

        for i in range(len(X)):
            img = X[i]
            label = str(y[i])
            mag = mags[i]

            save_path = os.path.join(
                save_base, split_name, mag, label, f"{split_name}_{i:05d}.png"
            )

            cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    save_split("train", X_train, y_train, mag_train)
    save_split("val", X_val, y_val, mag_val)
    save_split("test", X_test, y_test, mag_test)

    print("✅ Magnification-aware split saved")

if __name__ == "__main__":
    print("🚀 Starting preprocessing pipeline...")

    correct_path = extract_path
    create_splits(correct_path)

    print("🎉 All done!")
