
import streamlit as st
import app as predictor

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")




with st.form("house_form"):
    st.subheader("Property Details")

    area = st.number_input(
        "Area (square feet)",
        min_value=100,
        max_value=100000,
        value=1500,
        step=100
    )

    rooms = st.number_input(
        "Number of rooms",
        min_value=1,
        max_value=30,
        value=3,
        step=1
    )

    build_year = st.number_input(
        "Construction year",
        min_value=1900,
        max_value=predictor.CURRENT_YEAR,
        value=2015,
        step=1
    )

    location = st.selectbox(
    "Location",
    predictor.LOCATIONS,
    index=predictor.LOCATIONS.index("Lucknow")
)
    street_type = st.selectbox(
        "Street type",
        predictor.STREET_TYPES
    )

    furnishing = st.selectbox(
    "Furnishing",
    predictor.FURNISHING_TYPES,
    index=predictor.FURNISHING_TYPES.index("Semi-Furnished")
)

    property_type = st.selectbox(
        "Property type",
        predictor.PROPERTY_TYPES
    )

    has_pool = st.selectbox(
        "Swimming pool",
        predictor.POOL_OPTIONS
    )
    confirm_details = st.checkbox(
    "I have reviewed and confirmed the property details."
    )
    submitted = st.form_submit_button(
        "Predict House Price",
        type="primary",
        use_container_width=True
    )



if submitted:
    if not confirm_details:
        st.warning(
            "Please confirm the property details before predicting."
        )
        st.stop()

    inputs = {
        "area_sqft": float(area),
        "rooms": int(rooms),
        "build_year": int(build_year),
        "location": location,
        "street_type": street_type,
        "furnishing": furnishing,
        "property_type": property_type,
        "has_pool": has_pool
    }

    try:
        with st.spinner("Calculating estimated price..."):
            (
                price,
                age,
                area_per_room,
                luxury_score,
                is_new
            ) = predictor.predict_price(inputs)

        st.success("Prediction completed successfully!")

        st.subheader("Estimated Property Price")
        st.metric(
            label="Predicted Price",
            value=f"₹{price:,.0f}"
        )

        st.subheader("Property Summary")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Area:** {area:,.0f} sq ft")
            st.write(f"**Rooms:** {rooms}")
            st.write(f"**Location:** {location}")
            st.write(f"**Property type:** {property_type}")

        with col2:
            st.write(f"**Construction year:** {build_year}")
            st.write(f"**Property age:** {age} years")
            st.write(f"**Area per room:** {area_per_room:,.2f} sq ft")
            st.write(f"**Pool:** {has_pool}")

        

    except FileNotFoundError as error:
        st.error(
            "A required model file is missing. "
            "Check that all three .pkl files are in the project folder."
        )
        st.exception(error)

    except Exception as error:
        st.error("Prediction failed. Please check the project files.")
        st.exception(error)
