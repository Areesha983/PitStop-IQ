import joblib
import json
from pathlib import Path

model = joblib.load("models/pitstop_iq_selected_model.joblib")

with open("results/selected_model_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

print("MODEL PIPELINE")
print(model)

print("\nMODEL SUMMARY FEATURE COLUMNS")
for feature in summary["feature_columns"]:
    print(feature)

print("\nCLASSIFICATION THRESHOLD")
print(summary["classification_threshold"])

print("\nPIPELINE STEPS")
for name, step in model.steps:
    print(f"\n{name}: {type(step).__name__}")
    if hasattr(step, "transformers"):
        for transformer_name, transformer, columns in step.transformers:
            print("  Transformer:", transformer_name)
            print("  Type:", type(transformer).__name__)
            print("  Columns:", list(columns))
