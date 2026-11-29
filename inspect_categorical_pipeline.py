import joblib

model = joblib.load("models/pitstop_iq_selected_model.joblib")
preprocessor = model.named_steps["preprocessor"]

categorical_pipeline = preprocessor.named_transformers_["categorical"]

print("CATEGORICAL PIPELINE")
print(categorical_pipeline)

print("\nCATEGORICAL STEPS")
for name, step in categorical_pipeline.steps:
    print(f"\n{name}: {type(step).__name__}")
    if hasattr(step, "categories_"):
        print("Learned categories:")
        for column, categories in zip(
            ["Compound", "FreshTyre", "Rainfall", "TrackStatus"],
            step.categories_
        ):
            print(f"{column}: {categories}")
