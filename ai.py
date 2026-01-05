import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np

# -------------------------------
# Load pre-trained model and scaler
# -------------------------------
try:
    model = joblib.load("diabetes_model.pkl")
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    messagebox.showerror("Error", f"Model or Scaler file missing: {e}")
    raise SystemExit

# -------------------------------
# Prediction Function
# -------------------------------
def predict_diabetes():
    try:
        # Read user input
        values = [
            float(entry_pregnancies.get()),
            float(entry_glucose.get()),
            float(entry_blood_pressure.get()),
            float(entry_skin_thickness.get()),
            float(entry_insulin.get()),
            float(entry_bmi.get()),
            float(entry_dpf.get()),
            float(entry_age.get())
        ]

        # Preprocess the input
        input_data = np.array(values).reshape(1, -1)
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_scaled)[0]

        # Display result
        if prediction == 1:
            messagebox.showinfo("Result", "⚠️ High risk of Diabetes detected.")
        else:
            messagebox.showinfo("Result", "✅ No Diabetes detected.")
    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values.")
    except Exception as e:
        messagebox.showerror("Error", f"Unexpected error: {e}")

# -------------------------------
# Tkinter UI Setup
# -------------------------------
root = tk.Tk()
root.title("Diabetes Prediction App")
root.geometry("500x550")
root.configure(bg="#f4f4f4")

# Heading
tk.Label(root, text="Diabetes Prediction System", font=("Helvetica", 18, "bold"), bg="#f4f4f4", fg="#2c3e50").pack(pady=15)

# Frame for inputs
frame = tk.Frame(root, bg="#f4f4f4")
frame.pack(pady=10)

# Input fields
labels = [
    "Pregnancies", "Glucose Level", "Blood Pressure", "Skin Thickness",
    "Insulin Level", "BMI", "Diabetes Pedigree Function", "Age"
]
entries = []

for label in labels:
    tk.Label(frame, text=label, font=("Arial", 12), bg="#f4f4f4").pack(pady=3)
    entry = tk.Entry(frame, font=("Arial", 12), width=25, justify='center')
    entry.pack(pady=3)
    entries.append(entry)

# Unpack entries
(entry_pregnancies, entry_glucose, entry_blood_pressure, entry_skin_thickness,
 entry_insulin, entry_bmi, entry_dpf, entry_age) = entries

# Predict Button
tk.Button(
    root,
    text="Predict Diabetes",
    font=("Arial", 14, "bold"),
    bg="#2ecc71",
    fg="white",
    width=18,
    pady=8,
    command=predict_diabetes
).pack(pady=20)

# Footer
tk.Label(root, text="Developed with ❤️ using Machine Learning", font=("Arial", 10), bg="#f4f4f4", fg="#555").pack(side="bottom", pady=10)

# Run the app
root.mainloop()
