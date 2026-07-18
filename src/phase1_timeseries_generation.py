import numpy as np
import pandas as pd
import os


# CONFIGURATION

NUM_SUBJECTS = 200
TIME_STEPS = 10
DISORDERS = ["Anxiety", "Depression", "Stress"]

OUTPUT_PATH = "data/eeg_time_series.csv"


# CREATE DATA FOLDER IF NOT EXISTS

os.makedirs("data", exist_ok=True)


# BASE PATTERNS (REALISTIC EEG)

def base_pattern(disorder):
    if disorder == "Anxiety":
        return np.array([0.3, 0.5, 0.3, 0.8, 0.5])
    elif disorder == "Depression":
        return np.array([0.6, 0.7, 0.3, 0.3, 0.3])
    elif disorder == "Stress":
        return np.array([0.4, 0.4, 0.3, 0.7, 0.6])


# GENERATE TIME-SERIES DATA

data = []

for subject_id in range(NUM_SUBJECTS):

    disorder = np.random.choice(DISORDERS)
    base = base_pattern(disorder)

    for t in range(TIME_STEPS):
        # Add temporal variation + noise
        noise = np.random.normal(0, 0.05, 5)
        trend = np.sin(t / TIME_STEPS * np.pi) * 0.05

        eeg_values = base + noise + trend

        # Ensure values are within range [0,1]
        eeg_values = np.clip(eeg_values, 0, 1)

        data.append([
            subject_id,
            t,
            eeg_values[0],  # delta
            eeg_values[1],  # theta
            eeg_values[2],  # alpha
            eeg_values[3],  # beta
            eeg_values[4],  # gamma
            disorder
        ])


# CREATE DATAFRAME

columns = [
    "subject_id",
    "time_step",
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "disorder_label"
]

df = pd.DataFrame(data, columns=columns)

# SAVE DATASET

df.to_csv(OUTPUT_PATH, index=False)

print("Time-series EEG dataset generated successfully!")
print("Saved to:", OUTPUT_PATH)
print(df.head())