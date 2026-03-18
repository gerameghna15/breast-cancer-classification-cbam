import os
import cv2
import random
from tqdm import tqdm

# ===============================
# BASE DIRECTORY (IMPORTANT)
# ===============================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ===============================
# AUGMENTATION FUNCTIONS
# ===============================
def strong_augment(img):
    # Flip
    img = cv2.flip(img, 1)

    # Rotation
    angle = random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Zoom
    zoom = random.uniform(1.0, 1.1)
    img_zoomed = cv2.resize(img, None, fx=zoom, fy=zoom)

    zh, zw = img_zoomed.shape[:2]
    startx = max((zw - w) // 2, 0)
    starty = max((zh - h) // 2, 0)

    img = img_zoomed[starty:starty + h, startx:startx + w]

    return cv2.resize(img, (w, h))


def light_augment(img):
    # Random flip
    if random.random() < 0.5:
        img = cv2.flip(img, 1)

    # Mild rotation
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)

    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


# ===============================
# AUGMENT DATASET
# ===============================
def augment_dataset(train_dir=None, aug_per_image=2):

    # Fix path issue
    if train_dir is None:
        train_dir = os.path.join(BASE_DIR, "data", "processed", "train")

    magnifications = ["40X", "100X", "200X", "400X"]
    classes = ["0", "1"]

    print(f"📂 Using training directory: {train_dir}")

    for mag in magnifications:
        for label in classes:

            class_dir = os.path.join(train_dir, mag, label)

            if not os.path.exists(class_dir):
                print(f"⚠️ Skipping missing folder: {class_dir}")
                continue

            images = [f for f in os.listdir(class_dir) if f.endswith(".png")]

            print(f"🔍 {mag} | Class {label} → {len(images)} images")

            for fname in tqdm(images, desc=f"Augmenting {mag} class {label}"):

                img_path = os.path.join(class_dir, fname)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                base = os.path.splitext(fname)[0]

                for i in range(aug_per_image):

                    # Apply stronger augmentation to class 0 (you can change this later if needed)
                    if label == "0":
                        aug = strong_augment(img.copy())
                    else:
                        aug = light_augment(img.copy())

                    aug_name = f"{base}_aug{i+1}.png"
                    save_path = os.path.join(class_dir, aug_name)

                    cv2.imwrite(save_path, aug)

    print("✅ Augmentation complete!")


# ===============================
# MAIN EXECUTION
# ===============================
if __name__ == "__main__":
    print("🚀 Starting augmentation pipeline...")

    augment_dataset()

    print("🎉 All done!")
