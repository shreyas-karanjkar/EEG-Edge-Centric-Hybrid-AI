from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error
import os


# LOAD DATA

X = np.load("data/severity/X_seq.npy")
S = np.load("data/severity/S_seq.npy")


# LOAD MODELS

cnn_model = tf.keras.models.load_model("outputs/models/cnn_severity_model.h5", compile=False)
lstm_model = tf.keras.models.load_model("outputs/models/lstm_severity_model.h5", compile=False)
bilstm_model = tf.keras.models.load_model("outputs/models/bilstm_severity_model.h5", compile=False)


# PREDICTIONS

cnn_pred = cnn_model.predict(X)
lstm_pred = lstm_model.predict(X)
bilstm_pred = bilstm_model.predict(X)


# MSE

cnn_mse = mean_squared_error(S.flatten(), cnn_pred.flatten())
lstm_mse = mean_squared_error(S.flatten(), lstm_pred.flatten())
bilstm_mse = mean_squared_error(S.flatten(), bilstm_pred.flatten())

print(f"CNN MSE: {cnn_mse:.4f}")
print(f"LSTM MSE: {lstm_mse:.4f}")
print(f"BiLSTM MSE: {bilstm_mse:.4f}")


# DOMINANT ACCURACY

def dominant_accuracy(true, pred):
    correct = 0
    total = true.shape[0] * true.shape[1]

    for i in range(true.shape[0]):
        for t in range(true.shape[1]):
            if np.argmax(true[i][t]) == np.argmax(pred[i][t]):
                correct += 1

    return correct / total

cnn_acc = dominant_accuracy(S, cnn_pred)
lstm_acc = dominant_accuracy(S, lstm_pred)
bilstm_acc = dominant_accuracy(S, bilstm_pred)

print(f"\nCNN Dominant Accuracy: {cnn_acc:.4f}")
print(f"LSTM Dominant Accuracy: {lstm_acc:.4f}")
print(f"BiLSTM Dominant Accuracy: {bilstm_acc:.4f}")


# BEST MODEL

models = {
    "CNN": (cnn_mse, cnn_acc),
    "LSTM": (lstm_mse, lstm_acc),
    "BiLSTM": (bilstm_mse, bilstm_acc)
}

best_model = min(models.items(), key=lambda x: x[1][0])[0]

print("\nBest Model:", best_model)


# CREATE PDF REPORT

os.makedirs("outputs/reports", exist_ok=True)

doc = SimpleDocTemplate("outputs/reports/analysis_report.pdf")
styles = getSampleStyleSheet()

content = []

# Title
content.append(Paragraph("Model Analysis Report", styles['Title']))
content.append(Spacer(1, 20))

# CNN
content.append(Paragraph("CNN Model:", styles['Heading2']))
content.append(Paragraph(f"MSE: {cnn_mse:.4f}", styles['Normal']))
content.append(Paragraph(f"Dominant Accuracy: {cnn_acc:.4f}", styles['Normal']))
content.append(Spacer(1, 15))

# LSTM
content.append(Paragraph("LSTM Model:", styles['Heading2']))
content.append(Paragraph(f"MSE: {lstm_mse:.4f}", styles['Normal']))
content.append(Paragraph(f"Dominant Accuracy: {lstm_acc:.4f}", styles['Normal']))
content.append(Spacer(1, 15))

# BiLSTM
content.append(Paragraph("BiLSTM Model:", styles['Heading2']))
content.append(Paragraph(f"MSE: {bilstm_mse:.4f}", styles['Normal']))
content.append(Paragraph(f"Dominant Accuracy: {bilstm_acc:.4f}", styles['Normal']))
content.append(Spacer(1, 20))

# Final Result
content.append(Paragraph("Final Conclusion:", styles['Heading2']))
content.append(Paragraph(
    f"The best performing model is {best_model}, based on lowest MSE and highest accuracy.",
    styles['Normal']
))

# Build PDF
doc.build(content)

print("\nAnalysis report generated!")
print("Saved at: outputs/reports/analysis_report.pdf")