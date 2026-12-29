
import app
import pandas as pd

base = {
    "area_sqft": 1500,
    "rooms": 3,
    "build_year": 2015,
    "location": "Delhi",
    "street_type": "Main Road",
    "furnishing": "Semi-Furnished",
    "property_type": "Apartment",
    "has_pool": "No",
}

model, scaler, columns = app.load_assets()

for label, changes in [
    ("Delhi", {}),
    ("Lucknow", {"location": "Lucknow"}),
    ("Gurugram", {"location": "Gurugram"}),
    ("Semi-Furnished", {}),
    ("Unfurnished", {"furnishing": "Unfurnished"}),
]:
    values = {**base, **changes}

    frame, age, area_per_room, luxury, is_new = (
        app.build_input_frame(values, columns)
    )

    scaled = scaler.transform(frame)
    prediction = model.predict(scaled)[0]

    print(f"\n--- {label} ---")
    print("Prediction:", round(float(prediction), 2))

    for feature in [
        "Location_Lucknow",
        "Location_Gurugram",
        "Furnishing_Semi-Furnished",
        "Furnishing_Unfurnished",
    ]:
        if feature in frame.columns:
            idx = list(frame.columns).index(feature)
            print(
                f"{feature}: raw={frame.iloc[0, idx]}, "
                f"scaled={scaled[0, idx]:.4f}"
            )
