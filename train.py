# ============================================================
# WIDTH PREDICTION TRAINING (IMAGE → WIDTH ONLY)
# ============================================================

import os
import pandas as pd
import numpy as np
import cv2
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping


# Create model folder
os.makedirs("model", exist_ok=True)

# ============================================================
# 1️⃣ LOAD DATASET
# ============================================================

df = pd.read_csv("updated_file.csv")
print("✅ Dataset loaded:", df.shape)

image_paths = df["TopView_Image"].values
width = df["Width"].values

# ============================================================
# 2️⃣ SCALE WIDTH VALUES
# ============================================================

width_scaler = MinMaxScaler()
width_scaled = width_scaler.fit_transform(width.reshape(-1,1))
joblib.dump(width_scaler, "model/width_scaler.pkl")
print("✅ Width scaler saved!")

# ============================================================
# 3️⃣ LOAD & PROCESS IMAGES
# ============================================================

images = []
valid_idx = []

for i, path in enumerate(image_paths):
    if not os.path.exists(path):
        print("⚠️ Missing image:", path)
        continue

    img = cv2.imread(path)
    img = cv2.resize(img, (128, 128))
    images.append(img)
    valid_idx.append(i)

images = np.array(images) / 255.0
width_scaled = width_scaled[valid_idx]

print("✅ Loaded images:", images.shape)

# ============================================================
# 4️⃣ TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    images, width_scaled, test_size=0.2, random_state=42
)

# ============================================================
# 5️⃣ BUILD WIDTH CNN MODEL
# ============================================================

img_input = Input(shape=(128, 128, 3))

x = Conv2D(32, (3,3), activation='relu')(img_input)# extarct edges ,pattenrs
x = MaxPooling2D(2,2)(x)
x = Conv2D(64, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Conv2D(128, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Flatten()(x)
x = Dropout(0.3)(x)

output = Dense(1, activation="linear")(x)

model = Model(inputs=img_input, outputs=output)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

model.summary()

# ============================================================
# 6️⃣ CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(  #validation loss
    "model/width_cnn_model.h5",
    save_best_only=True,
    monitor="val_loss"
)

reduce_lr = ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5)
early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

# ============================================================
# 7️⃣ TRAIN MODEL
# ============================================================

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=8,
    callbacks=[checkpoint, reduce_lr, early_stop]
)

print("🎉 Width model trained and saved: model/width_cnn_model.h5")

