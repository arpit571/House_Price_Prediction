import argparse
import os
import warnings
from datetime import datetime

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CURRENT_YEAR = 2026

LOCATIONS = ["Delhi", "Gurugram", "Indore", "Jaipur", "Kanpur", "Lucknow", "Noida", "Prayagraj"]
STREET_TYPES = ["Corner Plot", "Gated Society", "Highway Facing", "Main Road", "Residential Lane"]
FURNISHING_TYPES = ["Furnished", "Semi-Furnished", "Unfurnished"]
PROPERTY_TYPES = ["Apartment", "Duplex", "Independent House", "Villa"]
POOL_OPTIONS = ["No", "Yes"]


def asset_path(filename):
    return os.path.join(BASE_DIR, filename)


def load_assets():
    required_files = ["house_price_model.pkl", "scaler.pkl", "model_columns.pkl"]
    missing_files = [name for name in required_files if not os.path.exists(asset_path(name))]
    if missing_files:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing_files))

    model = joblib.load(asset_path("house_price_model.pkl"))
    scaler = joblib.load(asset_path("scaler.pkl"))
    model_columns = joblib.load(asset_path("model_columns.pkl"))
    return model, scaler, model_columns


def choose_option(label, options, default=None):
    default = default or options[0]
    while True:
        print(f"\n{label}:")
        for index, option in enumerate(options, start=1):
            default_marker = " (default)" if option == default else ""
            print(f"  {index}. {option}{default_marker}")

        raw_value = input(f"Choose 1-{len(options)} or type value [{default}]: ").strip()
        if not raw_value:
            return default
        if raw_value.isdigit() and 1 <= int(raw_value) <= len(options):
            return options[int(raw_value) - 1]

        match = next((option for option in options if option.lower() == raw_value.lower()), None)
        if match:
            return match

        print("Invalid option. Please try again.")


def read_number(label, default, minimum=None, maximum=None, number_type=float):
    while True:
        raw_value = input(f"{label} [{default}]: ").strip()
        if not raw_value:
            value = default
        else:
            try:
                value = number_type(raw_value)
            except ValueError:
                print("Enter a valid number.")
                continue

        if minimum is not None and value < minimum:
            print(f"Value must be at least {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Value must be at most {maximum}.")
            continue
        return value


def collect_interactive_inputs():
    print("\nHouse Price Prediction")
    print("----------------------")
    print("Enter property details. Press Enter to use the shown default.")

    return {
        "area_sqft": read_number("Area in square feet", 1500.0, minimum=100.0),
        "rooms": read_number("Number of rooms", 3, minimum=1, number_type=int),
        "build_year": read_number(
            "Build year",
            2015,
            minimum=1900,
            maximum=datetime.now().year,
            number_type=int,
        ),
        "location": choose_option("Location", LOCATIONS, "Prayagraj"),
        "street_type": choose_option("Street type", STREET_TYPES, "Main Road"),
        "furnishing": choose_option("Furnishing", FURNISHING_TYPES, "Semi-Furnished"),
        "property_type": choose_option("Property type", PROPERTY_TYPES, "Apartment"),
        "has_pool": choose_option("Has pool", POOL_OPTIONS, "No"),
    }



def build_input_frame(values, model_columns):
    area = float(values["area_sqft"])
    rooms = int(values["rooms"])
    build_year = int(values["build_year"])

    has_pool = values["has_pool"]
    property_type = values["property_type"]
    furnishing = values["furnishing"]

    property_age = CURRENT_YEAR - build_year
    area_per_room = area / rooms

    luxury_score = (
        (1 if has_pool == "Yes" else 0)
        + (1 if furnishing == "Furnished" else 0)
        + (
            1
            if property_type in {"Villa", "Independent House"}
            else 0
        )
    )

    is_new_property = 1 if property_age <= 5 else 0

    # Create numeric features first.
    feature_values = {
        "Area_SqFt": area,
        "Rooms": rooms,
        "Build_Year": build_year,
        "Property_Age": property_age,
        "Area_Per_Room": area_per_room,
        "Luxury_Score": luxury_score,
        "Is_New_Property": is_new_property,
    }

    # Explicitly encode categories using the saved training columns.
    # This avoids the one-row pd.get_dummies(drop_first=True) bug.
    category_values = {
        "Location_": values["location"],
        "Street_Type_": values["street_type"],
        "Furnishing_": furnishing,
        "Property_Type_": property_type,
        "Has_Pool_": has_pool,
    }

    for column in model_columns:
        for prefix, selected_value in category_values.items():
            if column.startswith(prefix):
                category_name = column[len(prefix):]
                feature_values[column] = int(
                    selected_value == category_name
                )
                break

    # Missing reference-category dummy columns correctly remain absent;
    # any other missing model feature is initialized to zero.
    input_df = pd.DataFrame([feature_values])

    for column in model_columns:
        if column not in input_df.columns:
            input_df[column] = 0

    input_df = input_df[model_columns]

    return (
        input_df,
        property_age,
        area_per_room,
        luxury_score,
        is_new_property,
    )


def predict_price(values):
    model, scaler, model_columns = load_assets()
    input_df, property_age, area_per_room, luxury_score, is_new_property = build_input_frame(
        values, model_columns
    )
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    return prediction, property_age, area_per_room, luxury_score, is_new_property


def parse_args():
    parser = argparse.ArgumentParser(description="Terminal based house price prediction.")
    parser.add_argument("--area-sqft", type=float, help="Area in square feet.")
    parser.add_argument("--rooms", type=int, help="Number of rooms.")
    parser.add_argument("--build-year", type=int, help="Year of construction.")
    parser.add_argument("--location", choices=LOCATIONS, help="Property location.")
    parser.add_argument("--street-type", choices=STREET_TYPES, help="Street type.")
    parser.add_argument("--furnishing", choices=FURNISHING_TYPES, help="Furnishing type.")
    parser.add_argument("--property-type", choices=PROPERTY_TYPES, help="Property type.")
    parser.add_argument("--has-pool", choices=POOL_OPTIONS, help="Whether property has a pool.")
    return parser.parse_args()


def values_from_args(args):
    values = {
        "area_sqft": args.area_sqft,
        "rooms": args.rooms,
        "build_year": args.build_year,
        "location": args.location,
        "street_type": args.street_type,
        "furnishing": args.furnishing,
        "property_type": args.property_type,
        "has_pool": args.has_pool,
    }
    if all(value is not None for value in values.values()):
        return values
    return None


def print_result(values, prediction, property_age, area_per_room, luxury_score, is_new_property):
    print("\nPrediction Result\n")
    print(f"Estimated fair market value: Rs. {prediction:,.0f}")
    print(f"Location: {values['location']}")
    print(f"Area: {values['area_sqft']:,.0f} sq ft")
    print(f"Rooms: {values['rooms']}")
    print(f"Build year: {values['build_year']}")
    print(f"Property age: {property_age} years")
    print(f"Area per room: {area_per_room:,.2f} sq ft")
    print(f"Luxury score: {luxury_score}")
    print(f"New property flag: {is_new_property}")


def main():
    args = parse_args()
    values = values_from_args(args) or collect_interactive_inputs()
    prediction, property_age, area_per_room, luxury_score, is_new_property = predict_price(values)
    print_result(values, prediction, property_age, area_per_room, luxury_score, is_new_property)


if __name__ == "__main__":
    main()
