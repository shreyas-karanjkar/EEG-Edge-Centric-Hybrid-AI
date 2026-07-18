import numpy as np
import pandas as pd
import os

# -----------------------------
# LOAD ORIGINAL DATA
# -----------------------------
df = pd.read_csv("data/eeg_time_series.csv")

# -----------------------------
# DEFINE FEATURES
# -----------------------------
features = ["delta", "theta", "alpha", "beta", "gamma"]

# -----------------------------
# SYMPTOM MAPPING
# -----------------------------
symptom_map = {
    "Anxiety": ["Panic", "Restlessness", "Hyper-arousal", "Sleep disturbance"],
    "Depression": ["Low mood", "Fatigue", "Hopelessness", "Sleep issues"],
    "Stress": ["Tension", "Irritability", "Overthinking", "Sleep disturbance"]
}

# -----------------------------
# WEIGHT MATRICES (W)
# -----------------------------
weights = {
    "Anxiety": np.array([
        [0.2, 0.3, 0.1, 0.7, 0.5],
        [0.3, 0.4, 0.2, 0.6, 0.4],
        [0.2, 0.5, 0.1, 0.8, 0.6],
        [0.3, 0.4, 0.2, 0.5, 0.3]
    ]),
    
    "Depression": np.array([
        [0.6, 0.7, 0.3, 0.2, 0.2],
        [0.5, 0.6, 0.3, 0.3, 0.2],
        [0.7, 0.8, 0.2, 0.2, 0.3],
        [0.5, 0.6, 0.3, 0.3, 0.2]
    ]),
    
    "Stress": np.array([
        [0.4, 0.3, 0.2, 0.7, 0.6],
        [0.3, 0.4, 0.2, 0.6, 0.5],
        [0.2, 0.3, 0.1, 0.7, 0.6],
        [0.3, 0.4, 0.2, 0.5, 0.4]
    ])
}

# -----------------------------
# GROUP BY SUBJECT
# -----------------------------
grouped = df.groupby("subject_id")

X_seq = []
S_seq = []
labels = []

# -----------------------------
# COMPUTE SEVERITY
# -----------------------------
for subject_id, group in grouped:
    
    group = group.sort_values("time_step")
    disorder = group["disorder_label"].iloc[0]
    
    W = weights[disorder]
    
    subject_X = []
    subject_S = []
    
    for _, row in group.iterrows():
        x = row[features].values
        
        # Compute severity
        S = W @ x   # (num_symptoms)
        
        subject_X.append(x)
        subject_S.append(S)
    
    X_seq.append(subject_X)
    S_seq.append(subject_S)
    labels.append(disorder)

# Convert to numpy
X_seq = np.array(X_seq, dtype=np.float32)
S_seq = np.array(S_seq, dtype=np.float32)

print("✅ X shape:", X_seq.shape)
print("✅ S shape:", S_seq.shape)

# -----------------------------
# SAVE DATA
# -----------------------------
os.makedirs("data/severity", exist_ok=True)

np.save("data/severity/X_seq.npy", X_seq)
np.save("data/severity/S_seq.npy", S_seq)

print("✅ Severity data saved!")