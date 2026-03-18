import os, random, json
import numpy as np
import tensorflow as tf

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from src.dataset import create_datasets
from src.model import build_cbam_dual_model
from src.model_baselines import build_cnn_baseline, build_mobilenet_baseline

# ===============================
# MODEL TYPE CONTROL (IMPORTANT)
# ===============================
MODEL_TYPE = "dual"   # "dual", "cnn", "mobilenet"


# ===============================
# REPRODUCIBILITY
# ===============================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ===============================
# BASE DIR + PATHS
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ===============================
# DATASET MODE
# ===============================
dual_input = True if MODEL_TYPE == "dual" else False

train_ds, val_ds, test_ds, class_weight_dict = create_datasets(dual_input=dual_input)

# ===============================
# MODEL SELECTION
# ===============================
if MODEL_TYPE == "dual":
    model = build_cbam_dual_model()

elif MODEL_TYPE == "cnn":
    model = build_cnn_baseline()

elif MODEL_TYPE == "mobilenet":
    model = build_mobilenet_baseline()

# ===============================
# COMPILE
# ===============================
model.compile(
    optimizer=Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ===============================
# CALLBACKS
# ===============================
MODEL_NAME = f"{MODEL_TYPE}_model.keras"

callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, MODEL_NAME),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ===============================
# TRAIN
# ===============================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# ===============================
# SAVE OUTPUTS
# ===============================
with open(os.path.join(OUTPUT_DIR, f"{MODEL_TYPE}_history.json"), "w") as f:
    json.dump(history.history, f)

with open(os.path.join(OUTPUT_DIR, f"{MODEL_TYPE}_class_weights.json"), "w") as f:
    json.dump(class_weight_dict, f)

print(f"✅ Training complete — {MODEL_TYPE} model saved")
