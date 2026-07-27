import os
import joblib
import pandas as pd

from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer

# =====================================
# PATHS
# =====================================

DATA_PATH = "../Data/Base.csv"

MODEL_FOLDER = "../Models"

MODEL_PATH = os.path.join(MODEL_FOLDER, "ctgan_model.pkl")

os.makedirs(MODEL_FOLDER, exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

df = pd.read_csv(DATA_PATH)

print(df.head())

print("\nDataset Shape :", df.shape)

# =====================================
# BASIC PREPROCESSING
# =====================================

print("\nRemoving duplicate rows...")

df = df.drop_duplicates()

print("Checking Missing Values...")

print(df.isnull().sum())

# Fill missing values

for col in df.columns:

    if df[col].dtype == "object":

        df[col] = df[col].fillna(df[col].mode()[0])

    else:

        df[col] = df[col].fillna(df[col].median())

print("\nMissing Values Removed.")

# =====================================
# DETECT METADATA
# =====================================

print("\nDetecting Metadata...")

metadata = Metadata.detect_from_dataframe(data=df)

print("Metadata Created Successfully.")

# =====================================
# CREATE MODEL
# =====================================

print("\nCreating CTGAN Model...")

model = CTGANSynthesizer(

    metadata=metadata,

    epochs=300,

    verbose=True

)

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining Started...\n")

model.fit(df)

print("\nTraining Completed!")

# =====================================
# SAVE MODEL
# =====================================

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully.")

print(MODEL_PATH)

print("=" * 50)