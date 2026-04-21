# ============================================================
# GIS BUILDING VERIFICATION SYSTEM (CustomTkinter + CNN Width)
# FINAL VERSION – USER HEIGHT ONLY (2-DIGIT)
# ============================================================

import os
import re
import cv2
import numpy as np
import pandas as pd
import joblib
import sqlite3
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

# ---------------------------
# CONFIG / PATHS
# ---------------------------
MUNICIPAL_PATH = "municipal_data.csv"
DB_PATH = "gis_buildings_temp.db"
WIDTH_MODEL_PATH = "model/width_cnn_model.h5"
WIDTH_SCALER_PATH = "model/width_scaler.pkl"

# ---------------------------
# LOAD MODEL & SCALER
# ---------------------------
try:
    from tensorflow.keras.models import load_model
    width_cnn = load_model(WIDTH_MODEL_PATH, compile=False)
except:
    width_cnn = None

try:
    width_scaler = joblib.load(WIDTH_SCALER_PATH)
except:
    width_scaler = None

# ---------------------------
# DATABASE SETUP
# ---------------------------
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS temp_verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    Coordinates TEXT,
    Height REAL,
    Building_Type TEXT,
    Predicted_Width REAL,
    Area REAL,
    Predicted_Floors INTEGER,
    Predicted_Tax REAL,
    Alert_Status TEXT,
    Alert_Message TEXT,
    Timestamp TEXT
)
""")
conn.commit()

# ---------------------------
# IMAGE PREPROCESSING
# ---------------------------
def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (128, 128))
    return img.astype("float32") / 255.0

# ---------------------------
# INPUT VALIDATION
# ---------------------------
def validate_inputs(coords, height, btype, img_path):

    if not coords or not height or not btype or not img_path:
        messagebox.showerror("Error", "All fields are required.")
        return None

    coords = coords.replace(" ", "")
    if not re.fullmatch(r'^-?\d{1,2}\.\d+,-?\d{1,3}\.\d+$', coords):
        messagebox.showerror("Error", "Invalid GPS format.\nUse: 12.9716,77.5946")
        return None

    lat, lon = map(float, coords.split(","))
    if not (6 <= lat <= 38 and 68 <= lon <= 98):
        messagebox.showerror("Error", "Coordinates must be within India.")
        return None

    # 🔒 HEIGHT: 2-DIGIT ONLY (10–99)
    try:
        height_val = float(height)
        if height_val < 10 or height_val >= 100:
            raise ValueError
    except:
        messagebox.showerror(
            "Invalid Height",
            "Height must be a TWO-DIGIT value (10–99 meters).\nExamples: 12, 14.5, 25.75"
        )
        return None

    btype = btype.lower().strip()
    if btype == "commercial":
        btype = "corporate"
    if btype not in ["residential", "corporate"]:
        messagebox.showerror("Error", "Type must be Residential or Corporate.")
        return None

    if not os.path.exists(img_path):
        messagebox.showerror("Error", "Image not found.")
        return None

    return lat, lon, height_val, btype

# ---------------------------
# MAIN PREDICTION
# ---------------------------
def predict_all():

    data = validate_inputs(
        coord_entry.get(),
        height_entry.get(),
        type_entry.get(),
        selected_image.get()
    )
    if not data:
        return

    lat, lon, height_val, btype = data

    img = preprocess_image(selected_image.get())
    pred_scaled = width_cnn.predict(np.expand_dims(img, 0))
    width_val = float(width_scaler.inverse_transform(pred_scaled)[0][0])

    floor_h = 3.0 if btype == "residential" else 3.5
    tax_rate = 12.5 if btype == "residential" else 18.0

    floors_pred = round(height_val / floor_h)
    area_pred = width_val * height_val
    tax_pred = area_pred * floors_pred * tax_rate

    status = "OK"
    messages = []

    if os.path.exists(MUNICIPAL_PATH):
        muni = pd.read_csv(MUNICIPAL_PATH)
        muni[["lat", "lon"]] = muni["Coordinates"].str.replace(" ", "").str.split(",", expand=True).astype(float)

        match = muni[
            (abs(muni["lat"] - lat) < 0.0001) &
            (abs(muni["lon"] - lon) < 0.0001)
        ]

        if not match.empty:
            m = match.iloc[0]
            muni_floors = int(m.get("Floors", 0))
            muni_tax = float(m.get("Total_Tax", 0))
            muni_type = str(m.get("Building_Type", "")).lower().strip()

            if muni_type and muni_type != btype:
                messages.append(f"Type Mismatch (CSV={muni_type})")

            if floors_pred > muni_floors:
                messages.append(f"Extra Floors = {floors_pred - muni_floors}")

            if tax_pred > muni_tax:
                messages.append(f"Underpaid Tax = ₹{tax_pred - muni_tax:,.2f}")
        else:
            messages.append("No municipal record found.")

    if messages:
        status = "FLAGGED"

    msg_text = "\n".join(messages) if messages else "All municipal records match."

    cursor.execute("""
    INSERT INTO temp_verifications VALUES
    (NULL,?,?,?,?,?,?,?,?,?)
    """, (
        f"{lat},{lon}", height_val, btype, width_val,
        area_pred, floors_pred, tax_pred,
        status, msg_text,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()

    status_label.configure(
        text=f"STATUS: {status}",
        text_color="green" if status == "OK" else "red"
    )
    msg_label.configure(text=msg_text)

    result_box.delete("1.0", "end")
    result_box.insert("end",
        f"Coordinates: {lat},{lon}\n"
        f"Type: {btype.capitalize()}\n"
        f"Height (User): {height_val} m\n"
        f"Predicted Width: {width_val:.2f} m\n"
        f"Area: {area_pred:.2f} sq.m\n"
        f"Floors (pred): {floors_pred}\n"
        f"Tax (pred): ₹{tax_pred:,.2f}\n\n"
        f"Verification:\n{msg_text}"
    )

# ---------------------------
# GUI
# ---------------------------
root = ctk.CTk()
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")
root.geometry("1100x820")
root.title("GIS Building Verification System")

selected_image = tk.StringVar()

def choose_image():
    path = filedialog.askopenfilename(filetypes=[("Images","*.jpg *.png *.jpeg")])
    if path:
        selected_image.set(path)
        img_label.configure(text="Image Selected ✓")

ctk.CTkLabel(root, text="🏛 GIS Building Verification System",
             font=("Segoe UI", 26, "bold")).pack(pady=15)

frame = ctk.CTkFrame(root)
frame.pack(padx=30, pady=10, fill="x")

coord_entry = ctk.CTkEntry(frame, placeholder_text="12.9716,77.5946")
coord_entry.pack(pady=5)

height_entry = ctk.CTkEntry(frame, placeholder_text="Height (10–99 m)")
height_entry.pack(pady=5)

type_entry = ctk.CTkEntry(frame, placeholder_text="Residential / Corporate")
type_entry.pack(pady=5)

ctk.CTkButton(frame, text="Upload Image", command=choose_image).pack(pady=5)
img_label = ctk.CTkLabel(frame, text="No Image Selected")
img_label.pack()

ctk.CTkButton(frame, text="Predict & Compare", command=predict_all).pack(pady=10)

result_box = ctk.CTkTextbox(root, height=300)
result_box.pack(fill="both", expand=True, padx=30, pady=10)

status_label = ctk.CTkLabel(root, text="STATUS: READY", font=("Segoe UI", 18, "bold"))
status_label.pack()

msg_label = ctk.CTkLabel(root, text="", wraplength=800)
msg_label.pack(pady=5)

root.mainloop()