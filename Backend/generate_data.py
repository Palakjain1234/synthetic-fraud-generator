import os
import joblib

# ============================
# PATHS
# ============================

MODEL_PATH = "../Models/ctgan_model.pkl"

OUTPUT_FOLDER = "../Generated"

OUTPUT_FILE = os.path.join(

    OUTPUT_FOLDER,

    "synthetic_data.csv"

)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================

print("Loading Model...")

model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully.")

# ============================

rows = int(input("\nEnter Number of Synthetic Rows : "))

print("\nGenerating Data...")

synthetic = model.sample(num_rows=rows)

synthetic.to_csv(

    OUTPUT_FILE,

    index=False

)

print("\nSynthetic Dataset Generated Successfully!")

print("Saved At :")

print(OUTPUT_FILE)

print("\nPreview")

print(synthetic.head())