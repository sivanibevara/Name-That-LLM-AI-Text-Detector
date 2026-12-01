import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import accuracy_score

print("="*60)
print("  LOADING DATASET & TRAINING LLM DETECTION MODEL...")
print("="*60)

# 1. Load Dataset & Get Info
train = pd.read_csv("train.csv")
num_rows, num_cols = train.shape
llm_classes = sorted(train["model"].dropna().unique().tolist())
num_classes = len(llm_classes)

print(f"Dataset Shape -> Rows: {num_rows}, Columns: {num_cols}")
print(f"Total LLM Classes: {num_classes}")
print("Classes List:", llm_classes)

X = train["text"].fillna("")
y = train["model"]

# 2. Train-Validation Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Feature Extraction (Word + Char TF-IDF)
print("Extracting features using TF-IDF...")
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=25000, sublinear_tf=True))
])

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

# 4. Train Classifier & Calculate Accuracy
print("Training Logistic Regression model...")
model = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)

val_preds = model.predict(X_val_vec)
model_accuracy = accuracy_score(y_val, val_preds) * 100
print(f"Model Training Complete! Accuracy: {model_accuracy:.2f}%\n")


# --- 5. GUI SETUP (Pro Layout) ---
root = tk.Tk()
root.title("Name That LLM - AI Text Forensics Dashboard")
root.geometry("720x770")
root.config(bg="#eef2f6")

# Progress Bar Styles
style = ttk.Style()
style.theme_use("clam")
style.configure("Top1.Horizontal.TProgressbar", troughcolor="#e2e8f0", background="#10b981", thickness=16)
style.configure("Other.Horizontal.TProgressbar", troughcolor="#e2e8f0", background="#3b82f6", thickness=14)

# Header Banner
header_frame = tk.Frame(root, bg="#0f172a", pady=14)
header_frame.pack(fill=tk.X)

tk.Label(header_frame, text="🔍 NAME THAT LLM — AI TEXT DETECTOR", font=("Segoe UI", 15, "bold"), bg="#0f172a", fg="#ffffff").pack()
tk.Label(
    header_frame,
    text=f"TF-IDF + Logistic Regression  |  {num_classes} LLM Classes  |  Accuracy: {model_accuracy:.2f}%",
    font=("Segoe UI", 9, "bold"),
    bg="#0f172a",
    fg="#38bdf8"
).pack(pady=(3, 0))

# Function to show all LLM Classes in a Pop-up window
def show_classes_window():
    classes_win = tk.Toplevel(root)
    classes_win.title("Supported LLM Classes")
    classes_win.geometry("400x450")
    classes_win.config(bg="#f8fafc")
    
    tk.Label(classes_win, text=f"Total Supported Models ({num_classes})", font=("Segoe UI", 12, "bold"), bg="#f8fafc", fg="#0f172a").pack(pady=10)
    
    # Listbox with Scrollbar for classes
    frame = tk.Frame(classes_win, bg="#f8fafc")
    frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
    
    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    lb = tk.Listbox(frame, font=("Segoe UI", 10), yscrollcommand=scrollbar.set, bg="#ffffff", fg="#334155")
    for cls in llm_classes:
        lb.insert(tk.END, f" • {cls.upper()}")
    lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.config(command=lb.yview)
    
    tk.Button(classes_win, text="Close", font=("Segoe UI", 10, "bold"), bg="#475569", fg="white", command=classes_win.destroy, padx=20, pady=5).pack(pady=10)

# Input Card
input_card = tk.Frame(root, bg="#ffffff", bd=1, relief=tk.SOLID, padx=18, pady=12)
input_card.pack(fill=tk.X, padx=25, pady=(14, 8))

top_row = tk.Frame(input_card, bg="#ffffff")
top_row.pack(fill=tk.X, pady=(0, 6))

tk.Label(top_row, text="Input Text / Paragraph:", font=("Segoe UI", 11, "bold"), bg="#ffffff", fg="#1e293b").pack(side=tk.LEFT)
count_lbl = tk.Label(top_row, text="Words: 0  |  Chars: 0", font=("Segoe UI", 9), bg="#ffffff", fg="#64748b")
count_lbl.pack(side=tk.RIGHT)

text_box = tk.Text(input_card, wrap=tk.WORD, height=7, font=("Segoe UI", 10), bg="#f8fafc", fg="#0f172a", relief=tk.GROOVE, bd=1, padx=8, pady=8)
text_box.pack(fill=tk.X)

def update_counts(event=None):
    content = text_box.get("1.0", tk.END).strip()
    words = len(content.split()) if content else 0
    chars = len(content)
    count_lbl.config(text=f"Words: {words}  |  Chars: {chars}")

text_box.bind("<KeyRelease>", update_counts)

# Action Functions
last_result_summary = ""

def predict_llm():
    global last_result_summary
    text = text_box.get("1.0", tk.END).strip()
    if len(text) < 10:
        messagebox.showwarning("Input Needed", "Please enter or load a paragraph (at least 10 characters).")
        return

    input_vec = vectorizer.transform([text])
    predicted = model.predict(input_vec)[0]
    probs = model.predict_proba(input_vec)[0]
    top3_idx = np.argsort(probs)[::-1][:3]

    winner_lbl.config(text=f"🎯 PREDICTED SOURCE:  {predicted.upper()}", fg="#059669")
    last_result_summary = f"Predicted LLM: {predicted.upper()}\n"

    for i, idx in enumerate(top3_idx):
        name = model.classes_[idx]
        pct = probs[idx] * 100
        bar_labels[i].config(text=f"#{i+1}  {name}")
        bar_widgets[i]["value"] = pct
        bar_pcts[i].config(text=f"{pct:.2f}%")
        last_result_summary += f"#{i+1} {name}: {pct:.2f}%\n"

def load_sample():
    sample_row = train.sample(1).iloc[0]
    text_box.delete("1.0", tk.END)
    text_box.insert(tk.END, sample_row["text"])
    update_counts()
    winner_lbl.config(text="Sample loaded! Click 'Analyze & Identify LLM' to test.", fg="#0284c7")

def clear_all():
    global last_result_summary
    text_box.delete("1.0", tk.END)
    update_counts()
    last_result_summary = ""
    winner_lbl.config(text="Waiting for input text...", fg="#64748b")
    for i in range(3):
        bar_labels[i].config(text=f"#{i+1}  ---")
        bar_widgets[i]["value"] = 0
        bar_pcts[i].config(text="0.00%")

def copy_result():
    if not last_result_summary:
        messagebox.showinfo("Info", "No prediction result to copy yet!")
        return
    root.clipboard_clear()
    root.clipboard_append(last_result_summary)
    messagebox.showinfo("Copied", "Prediction results copied to clipboard!")

# Buttons Row (Added "View LLM Classes" button)
btn_frame = tk.Frame(root, bg="#eef2f6")
btn_frame.pack(pady=6)

tk.Button(btn_frame, text="📂 Load Sample", font=("Segoe UI", 9, "bold"), bg="#0284c7", fg="white", relief=tk.FLAT, padx=10, pady=6, cursor="hand2", command=load_sample).pack(side=tk.LEFT, padx=4)
tk.Button(btn_frame, text="⚡ Identify LLM", font=("Segoe UI", 9, "bold"), bg="#10b981", fg="white", relief=tk.FLAT, padx=10, pady=6, cursor="hand2", command=predict_llm).pack(side=tk.LEFT, padx=4)
tk.Button(btn_frame, text="📊 View Classes", font=("Segoe UI", 9, "bold"), bg="#8b5cf6", fg="white", relief=tk.FLAT, padx=10, pady=6, cursor="hand2", command=show_classes_window).pack(side=tk.LEFT, padx=4)
tk.Button(btn_frame, text="📋 Copy", font=("Segoe UI", 9, "bold"), bg="#475569", fg="white", relief=tk.FLAT, padx=10, pady=6, cursor="hand2", command=copy_result).pack(side=tk.LEFT, padx=4)
tk.Button(btn_frame, text="🗑️ Clear", font=("Segoe UI", 9, "bold"), bg="#ef4444", fg="white", relief=tk.FLAT, padx=10, pady=6, cursor="hand2", command=clear_all).pack(side=tk.LEFT, padx=4)

# Results Card
result_card = tk.Frame(root, bg="#ffffff", bd=1, relief=tk.SOLID, padx=18, pady=14)
result_card.pack(fill=tk.BOTH, expand=True, padx=25, pady=(6, 16))

winner_lbl = tk.Label(result_card, text="Waiting for input text...", font=("Segoe UI", 12, "bold"), bg="#ffffff", fg="#64748b")
winner_lbl.pack(anchor="w", pady=(0, 10))

tk.Label(result_card, text="Top 3 Confidence Breakdown:", font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#334155").pack(anchor="w", pady=(0, 6))

bar_labels = []
bar_widgets = []
bar_pcts = []

for i in range(3):
    row = tk.Frame(result_card, bg="#ffffff")
    row.pack(fill=tk.X, pady=5)

    lbl = tk.Label(row, text=f"#{i+1}  ---", font=("Segoe UI", 9, "bold"), bg="#ffffff", fg="#1e293b", width=22, anchor="w")
    lbl.pack(side=tk.LEFT)

    bar_style = "Top1.Horizontal.TProgressbar" if i == 0 else "Other.Horizontal.TProgressbar"
    pbar = ttk.Progressbar(row, style=bar_style, length=300, mode="determinate", maximum=100)
    pbar.pack(side=tk.LEFT, padx=10)

    pct_lbl = tk.Label(row, text="0.00%", font=("Segoe UI", 9, "bold"), bg="#ffffff", fg="#0f172a", width=8, anchor="e")
    pct_lbl.pack(side=tk.RIGHT)

    bar_labels.append(lbl)
    bar_widgets.append(pbar)
    bar_pcts.append(pct_lbl)

root.mainloop()