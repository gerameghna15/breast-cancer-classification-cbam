import os
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# ===============================
# BASE DIR (IMPORTANT)
# ===============================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

AUTOTUNE = tf.data.AUTOTUNE
image_size = (224, 224)

IMAGENET_MEAN = tf.constant([123.68, 116.779, 103.939], tf.float32)
IMAGENET_STD = tf.constant([58.393, 57.12, 57.375], tf.float32)

# ===============================
# GET IMAGE PATHS
# ===============================
def get_image_paths(base_dir):
    file_paths, labels = [], []

    for mag in ["40X", "100X", "200X", "400X"]:
        for cls in ["0", "1"]:
            cls_dir = os.path.join(base_dir, mag, cls)

            if not os.path.exists(cls_dir):
                continue

            for fname in os.listdir(cls_dir):
                if fname.endswith(".png"):
                    file_paths.append(os.path.join(cls_dir, fname))
                    labels.append(int(cls))

    print(f"📊 Loaded {len(file_paths)} images from {base_dir}")

    return np.array(file_paths), np.array(labels)

# ===============================
# PREPROCESS FUNCTION
# ===============================
def preprocess(file_path, label, dual_input=True):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, image_size)
    img = tf.cast(img, tf.float32)

    # Normalize
    img = (img - IMAGENET_MEAN) / IMAGENET_STD

    if dual_input:
        return (img, img), tf.one_hot(label, 2)
    else:
        return img, tf.one_hot(label, 2)

# ===============================
# CREATE DATASETS
# ===============================
def create_datasets(base=None, batch_size=16, dual_input=True):

    if base is None:
        base = os.path.join(BASE_DIR, "data", "processed")

    print(f"📂 Using dataset path: {base}")

    train_p, train_l = get_image_paths(os.path.join(base, "train"))
    val_p, val_l = get_image_paths(os.path.join(base, "val"))
    test_p, test_l = get_image_paths(os.path.join(base, "test"))

    # ===============================
    # CLASS WEIGHTS
    # ===============================
    class_weights = compute_class_weight(
        "balanced",
        classes=np.unique(train_l),
        y=train_l
    )
    cw = dict(enumerate(class_weights))

    print(f"⚖️ Class Weights: {cw}")

    # ===============================
    # TF DATA PIPELINES
    # ===============================
    train_ds = tf.data.Dataset.from_tensor_slices((train_p, train_l))
    train_ds = (
        train_ds
        .shuffle(10000)
        .map(lambda x, y: preprocess(x, y, dual_input), num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    val_ds = tf.data.Dataset.from_tensor_slices((val_p, val_l))
    val_ds = (
        val_ds
        .map(lambda x, y: preprocess(x, y, dual_input), num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    test_ds = tf.data.Dataset.from_tensor_slices((test_p, test_l))
    test_ds = (
        test_ds
        .map(lambda x, y: preprocess(x, y, dual_input), num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, test_ds, cw


# ===============================
# MAIN (FOR TESTING)
# ===============================
if __name__ == "__main__":
    print("🚀 Testing dataset pipeline...")

    # 🔵 Dual input test (for your main model)
    train_ds, val_ds, test_ds, cw = create_datasets(dual_input=True)

    for batch in train_ds.take(1):
        print("✅ Dual-input dataset working correctly!")

    # 🔴 Single input test (for baselines)
    train_ds, val_ds, test_ds, cw = create_datasets(dual_input=False)

    for batch in train_ds.take(1):
        print("✅ Single-input dataset working correctly!")

    print("🎉 All done!")
