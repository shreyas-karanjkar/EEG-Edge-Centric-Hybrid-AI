import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os


# LOAD DATA

df = pd.read_csv("data/eeg_time_series.csv")

print("Data loaded successfully")
print(df.head())

# FEATURES

features = ["delta", "theta", "alpha", "beta", "gamma"]

# GROUP BY SUBJECT (IMPORTANT)

grouped = df.groupby("subject_id")

X = []
y = []

for subject_id, group in grouped:
    group = group.sort_values("time_step")

    sequence = group[features].values   # shape (time_steps, features)
    label = group["disorder_label"].iloc[0]

    X.append(sequence)
    y.append(label)

X = np.array(X)
y = np.array(y)

print("Sequence shape:", X.shape)


# LABEL ENCODING

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Labels encoded:", list(encoder.classes_))


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)


# SAVE PROCESSED DATA

os.makedirs("data/processed", exist_ok=True)

np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_test.npy", y_test)

print("Processed data saved successfully!")