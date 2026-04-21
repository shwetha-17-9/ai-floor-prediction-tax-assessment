# 🏢 AI-Based Floor Prediction & Tax Assessment System

## 📌 Overview

This project is an **AI + GIS-based system** that predicts building characteristics using satellite/top-view images and verifies them against municipal records.

It helps detect:

* Unauthorized floors
* Incorrect building type
* Underpaid property tax

---

## 🚀 Features

* 📐 **Width Prediction using CNN (Image-based)**
* 🏢 **Floor Estimation from Height**
* 💰 **Tax Calculation (Residential / Corporate)**
* 📊 **Municipal Data Comparison**
* 🚨 **Automatic Flagging System (Fraud Detection)**
* 🗂️ **SQLite Database Storage**
* 🖥️ **Interactive GUI (CustomTkinter)**

---

## 🧠 AI Model

* Model: Convolutional Neural Network (CNN)
* Input: Top-view building image (128x128)
* Output: Predicted building width
* Scaling: MinMaxScaler used for normalization

---

## 📂 Project Structure

```
├── images/                  # Dataset images
├── img/                     # Additional images
├── model/                   # Saved model & scaler
│   ├── width_cnn_model.h5
│   ├── width_scaler.pkl
├── train.py                 # Model training
├── test.py                  # Test mode 1
├── test2.py                 # Test mode 2 (full input)
├── width.py
├── vdfg.py
├── municipal_data.csv       # Govt data
├── updated_file.csv         # Processed dataset
├── gis_buildings.db         # Main database
├── gis_buildings_temp.db    # Temp database
```

---

## 🧪 Test Modes

### 🔹 Test 1 – Auto Mode (Dataset-Based)

**File:** `test.py`

* Input: Coordinates only
* System automatically:

  * Fetches image + building data from dataset
  * Predicts width
  * Calculates floors & tax
  * Compares with municipal records

👉 Best for: **Demo using existing dataset**

---

### 🔹 Test 2 – Manual Mode (User Input)

**File:** `test2.py`

* Inputs:

  * Coordinates
  * Height (10–99 m)
  * Building Type (Residential / Corporate)
  * Image upload

* System:

  * Predicts width using CNN
  * Calculates area, floors, tax
  * Compares with municipal data
  * Flags mismatches

👉 Best for: **Real-world simulation / user testing**

---

## ⚙️ Installation

```bash
pip install numpy pandas opencv-python scikit-learn tensorflow joblib customtkinter pillow
```

---

## ▶️ How to Run

### 1️⃣ Train Model

```bash
python train.py
```

### 2️⃣ Run Test Mode 1

```bash
python test.py
```

### 3️⃣ Run Test Mode 2

```bash
python test2.py
```

---

## 📊 Output

The system provides:

* Predicted Width
* Area
* Number of Floors
* Tax Amount
* Verification Status:

  * ✅ OK
  * 🚨 FLAGGED (if mismatch found)

---

## 🛢️ Database

* `gis_buildings.db` → Stores verified buildings
* `gis_buildings_temp.db` → Stores user test records

---

## 📁 Dataset

Due to GitHub size limitations, the dataset (images) is not included in this repository.

🔗 Dataset Link: https://drive.google.com/drive/folders/1unDYTMcAgSOmeRimTVwBTosChdTPTsTX?usp=sharing

After downloading, place the folder in the root directory:
- images/

## ⚠️ Note
Make sure the folder structure remains the same, otherwise the model may not work correctly.

---

## 🔍 Use Case

* Smart City Planning
* Urban Monitoring
* Fraud Detection in Property Tax
* Government GIS Systems