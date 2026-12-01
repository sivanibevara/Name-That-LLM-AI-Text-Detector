# 🕵️ Name That LLM - AI Text Detector

AI Text Forensics Dashboard to identify which LLM generated a text among 18 LLMs.

## 🎯 Problem Statement
ChatGPT, Gemini, Claude, Llama lanti chala LLMs vachaka, oka text ni evaru rasaro telusukovadam kashtam ayyindi. Ee project aa text ni chusi, dani style, words ni batti e LLM rasindo predict chesthundi.

## 📊 Results
| Model | Accuracy |
| :--- | :--- |
| **TF-IDF + Logistic Regression** | **Best Model** |
| TF-IDF + Random Forest | Compared |
| TF-IDF + Naive Bayes | Compared |

**Total Classes: 18 LLMs**

## 🧠 How it Works?
1.  **Data Collection:** Different LLMs generate chesina texts ni collect chesam
2.  **TF-IDF Vectorization:** Text ni numbers la marcham - prathi LLM ki oka unique writing style untundi
3.  **Model Training:** Logistic Regression tho train chesam
4.  **Dashboard:** Streamlit lo oka beautiful dashboard chesam - text paste cheste, e LLM o chepthundi + confidence score kuda chupisthundi

## ✨ Features
- Paste any text & get prediction instantly
- Top 3 probable LLMs with confidence %
- Word Cloud & Style Analysis
- Interactive Dashboard

## 🛠️ Technologies Used
Python, Pandas, Scikit-learn, TF-IDF, Streamlit, Matplotlib, Seaborn

## 🚀 How to Run
```bash
pip install pandas scikit-learn streamlit matplotlib
streamlit run app.py
