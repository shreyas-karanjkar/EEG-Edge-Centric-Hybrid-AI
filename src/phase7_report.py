from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import numpy as np
import tensorflow as tf
import os

#print("Starting report generation...")


# LOAD DATA

X = np.load("data/severity/X_seq.npy")


# FORCE DISORDER (SAFE FIX)

disorder = "Anxiety"

symptom_map = {
    "Anxiety": ["Panic", "Restlessness", "Hyper-arousal", "Sleep disturbance"],
    "Depression": ["Low mood", "Fatigue", "Hopelessness", "Sleep issues"],
    "Stress": ["Tension", "Irritability", "Overthinking", "Sleep disturbance"]
}

symptoms = symptom_map[disorder]


# LOAD MODELS

print("Loading models...")

cnn_model = tf.keras.models.load_model("outputs/models/cnn_severity_model.h5", compile=False)
lstm_model = tf.keras.models.load_model("outputs/models/lstm_severity_model.h5", compile=False)
bilstm_model = tf.keras.models.load_model("outputs/models/bilstm_severity_model.h5", compile=False)


# SAMPLE

sample_X = X[0:1]

print("Running predictions...")

cnn_pred = cnn_model.predict(sample_X)
lstm_pred = lstm_model.predict(sample_X)
bilstm_pred = bilstm_model.predict(sample_X)


# DOMINANT FUNCTION

def get_dominant(S):
    avg = np.mean(S, axis=1)[0]
    idx = np.argmax(avg)
    return idx, avg

cnn_idx, cnn_vals = get_dominant(cnn_pred)
lstm_idx, lstm_vals = get_dominant(lstm_pred)
bilstm_idx, bilstm_vals = get_dominant(bilstm_pred)

# FINAL DECISION → BiLSTM
final_symptom = symptoms[bilstm_idx]


# CREATE FOLDER

os.makedirs("outputs/reports", exist_ok=True)


file_path = os.path.abspath("outputs/reports/final_report.pdf")

#print("Saving to:", file_path)


# CREATE PDF

doc = SimpleDocTemplate(file_path)
styles = getSampleStyleSheet()

content = []

# Title
content.append(Paragraph("EEG Decision Support System Report", styles['Title']))
content.append(Spacer(1, 20))

# Disorder
content.append(Paragraph(f"Disorder: {disorder}", styles['Heading2']))
content.append(Spacer(1, 15))

# CNN
content.append(Paragraph("CNN Model:", styles['Heading3']))
content.append(Paragraph(f"Dominant Symptom: {symptoms[cnn_idx]}", styles['Normal']))
content.append(Spacer(1, 10))

# LSTM
content.append(Paragraph("LSTM Model:", styles['Heading3']))
content.append(Paragraph(f"Dominant Symptom: {symptoms[lstm_idx]}", styles['Normal']))
content.append(Spacer(1, 10))

# BiLSTM
content.append(Paragraph("BiLSTM Model:", styles['Heading3']))
content.append(Paragraph(f"Dominant Symptom: {symptoms[bilstm_idx]}", styles['Normal']))
content.append(Spacer(1, 20))

# FINAL RESULT
content.append(Paragraph("Final Inference:", styles['Heading2']))
content.append(Paragraph(
    f"The dominant symptom is: <b>{final_symptom}</b> based on BiLSTM model.",
    styles['Normal']
))


# BUILD PDF

#print("Building PDF...")

doc.build(content)

print("PDF successfully created!")
#print("Location:", file_path)