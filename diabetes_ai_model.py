# -*- coding: utf-8 -*-
# diabetes_app_optimized.py

import sys
import time
import threading
import customtkinter as ctk
import tkinter as tk
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib

# Optional libraries
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    print("[ERROR] Missing package: imbalanced-learn. Install it using 'pip install imbalanced-learn'")
    raise

try:
    from scipy.stats import randint
except Exception:
    print("[ERROR] Missing package: scipy. Install it using 'pip install scipy'")
    raise

try:
    from PIL import Image, ImageTk
except Exception:
    pass

# -------- COLORS & FONTS --------
PRIMARY = "#1884cc"
SUCCESS = "#2ECC71"
LIGHT_BG = "#f5f8fd"
WHITE = "#FFFFFF"
FONT_SIZE = 18
BLUE = "#40A9FF"

# -------- ML MODEL SETUP --------
print("[INFO] Training and optimizing model... Please wait (this may take a few minutes).\n")

# ✅ Load dataset
df = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')

if 'Diabetes_binary' not in df.columns:
    raise KeyError("The dataset must contain the column 'Diabetes_binary'.")

X = df.drop('Diabetes_binary', axis=1)
y = df['Diabetes_binary']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Balance data
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# Hyperparameter tuning
param_dist = {
    'n_estimators': randint(100, 300),
    'max_depth': [None, 5, 10, 15],
    'min_samples_split': randint(2, 10),
    'min_samples_leaf': randint(1, 5),
    'class_weight': [None, 'balanced']
}

rf = RandomForestClassifier(random_state=42)
rand_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)
rand_search.fit(X_train_res, y_train_res)

model = rand_search.best_estimator_
print("[INFO] Best Parameters:", rand_search.best_params_)

# Evaluate model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

print(f"\n[RESULT] Model Accuracy: {acc*100:.2f}%")
print(f"[RESULT] ROC-AUC Score: {roc_auc:.3f}")
print("\n[INFO] Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump((model, scaler), 'diabetes_model.pkl')
print("\n[SAVED] Model successfully saved as 'diabetes_model.pkl'\n")

# -------- TKINTER GUI --------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")
app = ctk.CTk()
app.title("Diabetes Prediction System")
app.geometry("540x630")
app.minsize(480, 600)
app.configure(bg=LIGHT_BG)

# Load model
try:
    MODEL_GLOBAL, SCALER_GLOBAL = joblib.load('diabetes_model.pkl')
except Exception as e:
    print("[ERROR] Could not load model file:", e)
    raise

# -------- LOADING SCREEN --------
loading_frame = ctk.CTkFrame(app, fg_color=BLUE)
loading_frame.place(relx=0, rely=0, relwidth=1, relheight=1)

logo = ctk.CTkLabel(
    loading_frame, text="Diabetes Prediction", 
    font=ctk.CTkFont(size=34, weight="bold"), 
    text_color=WHITE, bg_color=BLUE
)
logo.place(relx=0.5, rely=0.34, anchor="center")

loading_text = ctk.CTkLabel(
    loading_frame,
    text="Loading Model...",
    font=ctk.CTkFont(size=22, weight="bold"),
    text_color=WHITE,
    bg_color=BLUE
)
loading_text.place(relx=0.5, rely=0.48, anchor="center")

circle_frame = ctk.CTkFrame(loading_frame, fg_color=BLUE, width=110, height=110)
circle_frame.place(relx=0.5, rely=0.7, anchor="center")
canvas = tk.Canvas(circle_frame, bg=BLUE, highlightthickness=0, width=110, height=110)
canvas.pack(fill="both", expand=True)
circle = canvas.create_oval(20, 20, 90, 90, fill=BLUE, outline=WHITE, width=7)

def pulse():
    for r in range(20):
        col = WHITE if r % 2 == 0 else "#FFD233"
        canvas.itemconfig(circle, outline=col)
        try:
            loading_frame.update()
        except tk.TclError:
            return
        time.sleep(0.1)

threading.Thread(target=pulse, daemon=True).start()

# -------- MAIN UI --------
def build_main_ui():
    loading_frame.place_forget()

    center_frame = ctk.CTkFrame(app, fg_color=LIGHT_BG)
    center_frame.place(relx=0.5, rely=0.5, anchor="center")

    title_lbl = ctk.CTkLabel(
        center_frame,
        text="Diabetes Prediction",
        font=ctk.CTkFont(size=28, weight="bold"),
        text_color=PRIMARY,
        bg_color=LIGHT_BG
    )
    title_lbl.pack(pady=(0, 10))

    stats_lbl = ctk.CTkLabel(
        center_frame,
        text=f"Model Accuracy: {acc*100:.2f}%  |  ROC-AUC: {roc_auc:.3f}",
        font=ctk.CTkFont(size=12),
        text_color="#555555"
    )
    stats_lbl.pack(pady=(0, 12))

    form_frame = ctk.CTkFrame(center_frame, corner_radius=26, fg_color="#f7faff", width=420, height=360)
    form_frame.pack()

    labels = ['HighBP', 'HighChol', 'BMI', 'Smoker', 'PhysActivity', 'Veggies', 'Sex', 'Age']
    entries = {}

    def focus_next(event, current_idx):
        next_idx = (current_idx + 1) % len(labels)
        entries[labels[next_idx]].focus_set()
        entries[labels[next_idx]].select_range(0, 'end')

    for i, label in enumerate(labels):
        entry_frame = ctk.CTkFrame(form_frame, corner_radius=14, fg_color="#e3eefc")
        entry_frame.pack(pady=6, padx=12, anchor="w", fill="x")

        lbl = ctk.CTkLabel(entry_frame, text=label, width=200, anchor="w", font=ctk.CTkFont(size=13))
        lbl.pack(side="left", padx=6)

        entry = ctk.CTkEntry(entry_frame, width=120, placeholder_text="Enter value", font=ctk.CTkFont(size=13))
        entry.pack(side="right", padx=10)
        entry.bind("<Return>", lambda event, idx=i: focus_next(event, idx))
        entries[label] = entry

    result_label = ctk.CTkLabel(center_frame, text="", font=ctk.CTkFont(size=20, weight="bold"), text_color="#338e4a")
    result_label.pack(pady=(14, 4))

    feedback_label = ctk.CTkLabel(center_frame, text="", font=ctk.CTkFont(size=28))
    feedback_label.pack()

    def animate_result(is_diabetic):
        msg = "Diabetic" if is_diabetic else "Not Diabetic"
        color = "#E74C3C" if is_diabetic else "#27AE60"
        for i in range(3):
            def step(idx=i):
                result_label.configure(text=msg, text_color=color, font=ctk.CTkFont(size=20 + idx*2, weight="bold"))
                feedback_label.configure(text="Positive" if is_diabetic else "Negative")
            app.after(i * 180, step)
        app.after(700, lambda: feedback_label.configure(text=""))

    def predict_diabetes():
        try:
            data = []
            for label in labels:
                val = entries[label].get().strip()
                if val == "":
                    raise ValueError("All fields are required.")
                data.append(float(val))

            scaled = SCALER_GLOBAL.transform([data])
            prediction = MODEL_GLOBAL.predict(scaled)[0]
            animate_result(prediction == 1)

        except ValueError as ve:
            result_label.configure(text=f"Input Error: {ve}", text_color="#E67E22", font=ctk.CTkFont(size=14))
            feedback_label.configure(text="")
            app.after(1500, lambda: result_label.configure(text=""))
        except Exception as e:
            result_label.configure(text=f"Error: {str(e)}", text_color="#C0392B", font=ctk.CTkFont(size=14))
            feedback_label.configure(text="")
            app.after(1500, lambda: result_label.configure(text=""))

    predict_btn = ctk.CTkButton(
        center_frame,
        text="Predict",
        width=200,
        height=56,
        font=ctk.CTkFont(size=18, weight="bold"),
        fg_color="#3498DB",
        hover_color="#3d74fb",
        corner_radius=20,
        command=predict_diabetes
    )
    predict_btn.pack(pady=(20, 8))

    exit_btn = ctk.CTkButton(
        center_frame,
        text="Exit",
        width=100,
        height=38,
        font=ctk.CTkFont(size=15),
        fg_color="#EEEEEE",
        hover_color="#fbdddd",
        text_color="#E74C3C",
        corner_radius=16,
        command=app.destroy
    )
    exit_btn.pack()

    app.after(200, lambda: entries[labels[0]].focus_set())

app.after(1200, build_main_ui)
app.mainloop()
