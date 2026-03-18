import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import get_image_paths
from src.model import SpatialAveragePooling, SpatialMaxPooling

# ===============================
# MODEL TYPE CONTROL
# ===============================
MODEL_TYPE = "dual"   # "dual", "cnn", "mobilenet"

# ===============================
# PATHS
# ===============================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODEL_PATH = os.path.join(BASE_DIR, "models", f"{MODEL_TYPE}_model.keras")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===============================
# LOAD MODEL
# ===============================
model = load_model(
    MODEL_PATH,
    custom_objects={
        "SpatialAveragePooling": SpatialAveragePooling,
        "SpatialMaxPooling": SpatialMaxPooling
    }
)

model.compile(
    optimizer=Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ===============================
# PREPROCESS
# ===============================
image_size = (224, 224)

IMAGENET_MEAN = tf.constant([123.68, 116.779, 103.939], tf.float32)
IMAGENET_STD = tf.constant([58.393, 57.12, 57.375], tf.float32)

DUAL_INPUT = True if MODEL_TYPE == "dual" else False

def preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, image_size)
    img = tf.cast(img, tf.float32)
    img = (img - IMAGENET_MEAN) / IMAGENET_STD

    if DUAL_INPUT:
        return (img, img)
    else:
        return img

# ===============================
# EVALUATE FUNCTION
# ===============================
def evaluate_split(paths, labels, split_name="test"):
    print(f"\n🔍 Evaluating {split_name} set ({len(paths)} samples)...")

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        lambda x, y: (preprocess(x), tf.one_hot(y, 2))
    ).batch(16)

    y_pred_probs = model.predict(dataset)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = labels

    acc = np.mean(y_pred == y_true)

    report = classification_report(
        y_true, y_pred,
        target_names=["Benign", "Malignant"],
        output_dict=True
    )

    cm = confusion_matrix(y_true, y_pred)

    print(f"\n📊 {split_name.upper()} Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["Benign", "Malignant"]))
    print("Confusion Matrix:\n", cm)

    return {
        "accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }

# ===============================
# LOAD TEST DATA
# ===============================
test_dir = os.path.join(BASE_DIR, "data", "processed", "test")

all_paths, all_labels = get_image_paths(test_dir)

results = {}

# ===============================
# OVERALL
# ===============================
results["overall"] = evaluate_split(all_paths, all_labels, "overall")

# ===============================
# MAGNIFICATION-WISE
# ===============================
magnifications = ["40X", "100X", "200X", "400X"]

for mag in magnifications:
    mag_paths = []
    mag_labels = []

    for path, label in zip(all_paths, all_labels):
        if mag.lower() in path.lower():
            mag_paths.append(path)
            mag_labels.append(label)

    mag_paths = np.array(mag_paths)
    mag_labels = np.array(mag_labels)

    if len(mag_paths) > 0:
        results[mag] = evaluate_split(mag_paths, mag_labels, mag)

# ===============================
# SAVE RESULTS
# ===============================
save_path = os.path.join(RESULTS_DIR, f"{MODEL_TYPE}_evaluation.json")

with open(save_path, "w") as f:
    json.dump(results, f, indent=4)

print(f"\n📁 Results saved for {MODEL_TYPE}")
print(f"✅ Evaluation results saved at: {save_path}")
