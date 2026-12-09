"""Streamlit Web Application: Real Estate Valuation & Price Intelligence."""

import pandas as pd
import plotly.express as px
import streamlit as st

from house_price.predict import InvalidPropertyError, load_model_assets, predict_batch, predict_house_price

try:
    st.set_page_config(page_title="Real Estate Property Valuation Engine", page_icon="🏡", layout="wide", initial_sidebar_state="expanded")
except Exception:
    pass

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .price-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        border-radius: 12px;
        padding: 1.8rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
    .price-title {
        font-size: 1.1rem;
        font-weight: 500;
        opacity: 0.9;
    }
    .price-amount {
        font-size: 2.6rem;
        font-weight: 800;
        margin: 0.4rem 0;
    }
    .price-range {
        font-size: 1.0rem;
        opacity: 0.85;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_housing_assets():
    return load_model_assets()


def main():
    st.markdown('<div class="main-header">🏡 Real Estate Valuation & Price Engine</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Production Regression Pipeline with XGBoost & Property Feature Intelligence</div>', unsafe_allow_html=True
    )

    try:
        model, metrics, feat_importances = get_housing_assets()
    except Exception as e:
        st.error(f"⚠️ Model artifacts not found. Please run the training script first: `python src/train.py`\n\nError: {e}")
        st.stop()

    # Sidebar: Preset Profiles and Inputs
    st.sidebar.header("📐 Property Characteristics")

    preset = st.sidebar.selectbox(
        "Load Preset Listing",
        [
            "Custom Input",
            "📍 Chennai Anna Nagar (3 BHK, 1500 sq.ft)",
            "📍 Mumbai Bandra West (4 BHK, 2400 sq.ft)",
            "📍 Bengaluru Whitefield (2 BHK, 1100 sq.ft)",
            "📍 Hyderabad Hitec City (3 BHK, 1650 sq.ft)",
        ],
    )

    defaults = {
        "Location": "Chennai - Anna Nagar",
        "Area_sqft": 1500,
        "Bedrooms": 3,
        "Bathrooms": 2,
        "Age_years": 8,
        "Furnishing": "Semi-Furnished",
        "Parking_spaces": 1,
        "Floor_level": 4,
        "Total_Floors": 12,
    }

    if preset == "📍 Chennai Anna Nagar (3 BHK, 1500 sq.ft)":
        defaults.update({"Location": "Chennai - Anna Nagar", "Area_sqft": 1500, "Bedrooms": 3, "Bathrooms": 2, "Age_years": 8})
    elif preset == "📍 Mumbai Bandra West (4 BHK, 2400 sq.ft)":
        defaults.update(
            {
                "Location": "Mumbai - Bandra West",
                "Area_sqft": 2400,
                "Bedrooms": 4,
                "Bathrooms": 4,
                "Age_years": 3,
                "Furnishing": "Fully-Furnished",
                "Parking_spaces": 2,
                "Total_Floors": 25,
                "Floor_level": 18,
            }
        )
    elif preset == "📍 Bengaluru Whitefield (2 BHK, 1100 sq.ft)":
        defaults.update(
            {
                "Location": "Bengaluru - Whitefield",
                "Area_sqft": 1100,
                "Bedrooms": 2,
                "Bathrooms": 2,
                "Age_years": 2,
                "Furnishing": "Semi-Furnished",
                "Parking_spaces": 1,
                "Total_Floors": 14,
                "Floor_level": 6,
            }
        )
    elif preset == "📍 Hyderabad Hitec City (3 BHK, 1650 sq.ft)":
        defaults.update(
            {
                "Location": "Hyderabad - Hitec City",
                "Area_sqft": 1650,
                "Bedrooms": 3,
                "Bathrooms": 3,
                "Age_years": 4,
                "Furnishing": "Fully-Furnished",
                "Parking_spaces": 2,
                "Total_Floors": 18,
                "Floor_level": 9,
            }
        )

    locations_list = [
        "Chennai - Anna Nagar",
        "Chennai - OMR",
        "Chennai - Velachery",
        "Bengaluru - Whitefield",
        "Bengaluru - Indiranagar",
        "Bengaluru - Electronic City",
        "Mumbai - Bandra West",
        "Mumbai - Andheri West",
        "Mumbai - Navi Mumbai",
        "Hyderabad - Hitec City",
        "Hyderabad - Gachibowli",
        "Pune - Wakad",
        "Pune - Koregaon Park",
        "Delhi NCR - Gurgaon",
        "Delhi NCR - Noida",
    ]

    with st.sidebar.expander("1. Location & Layout", expanded=True):
        location = st.selectbox(
            "Neighborhood & City",
            locations_list,
            index=locations_list.index(defaults["Location"]) if defaults["Location"] in locations_list else 0,
        )
        area_sqft = st.slider("Built-up Area (Sq.Ft)", min_value=400, max_value=5000, value=int(defaults["Area_sqft"]), step=25)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            bedrooms = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5], index=defaults["Bedrooms"] - 1)
        with col_b2:
            bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=defaults["Bathrooms"] - 1)

    with st.sidebar.expander("2. Building & Age", expanded=True):
        age_years = st.slider("Property Age (Years)", min_value=0, max_value=25, value=int(defaults["Age_years"]))
        furnishing = st.selectbox(
            "Furnishing Status",
            ["Unfurnished", "Semi-Furnished", "Fully-Furnished"],
            index=["Unfurnished", "Semi-Furnished", "Fully-Furnished"].index(defaults["Furnishing"]),
        )
        parking = st.selectbox("Dedicated Parking Spaces", [0, 1, 2, 3], index=defaults["Parking_spaces"])

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            total_floors = st.number_input("Total Floors", min_value=1, max_value=40, value=int(defaults["Total_Floors"]))
        with col_f2:
            floor_level = st.number_input(
                "Floor Level", min_value=1, max_value=int(total_floors), value=min(int(defaults["Floor_level"]), int(total_floors))
            )

    property_payload = {
        "Location": location,
        "Area_sqft": area_sqft,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age_years": age_years,
        "Furnishing": furnishing,
        "Parking_spaces": parking,
        "Floor_level": floor_level,
        "Total_Floors": total_floors,
    }

    tab1, tab2, tab3 = st.tabs(["💰 Property Valuation Calculator", "📊 Model Metrics & Importances", "📁 Batch Valuation"])

    with tab1:
        res = predict_house_price(property_payload)
        formatted_price = res["formatted_price"]
        range_str = res["price_range_formatted"]
        rate_sqft_str = res["formatted_sqft_rate"]
        cov = res["interval_coverage"]
        coverage_label = f"{cov:.0%} Valuation Interval" if cov else "Valuation Interval"

        col1, col2 = st.columns([1.3, 1.7])

        with col1:
            st.markdown(
                f"""
            <div class="price-card">
                <div class="price-title">Estimated Market Valuation</div>
                <div class="price-amount">{formatted_price}</div>
                <div class="price-range">{coverage_label}: <b>{range_str}</b></div>
            </div>
            """,
                unsafe_allow_html=True,
            )
            for w in res["warnings"]:
                st.warning(w)

            subcol1, subcol2 = st.columns(2)
            with subcol1:
                st.metric("Price per Sq.Ft", rate_sqft_str)
            with subcol2:
                st.metric("Total Rooms", f"{bedrooms + bathrooms} Rooms")

        with col2:
            st.subheader("📋 Property Valuation Breakdown")
            breakdown_data = [
                {"Characteristic": "Location", "Value": location},
                {"Characteristic": "Built-up Area", "Value": f"{area_sqft:,} sq.ft"},
                {"Characteristic": "Configuration", "Value": f"{bedrooms} BHK / {bathrooms} Baths"},
                {"Characteristic": "Property Age", "Value": "Brand New Construction" if age_years == 0 else f"{age_years} years old"},
                {"Characteristic": "Furnishing", "Value": furnishing},
                {"Characteristic": "Parking & Elevation", "Value": f"{parking} Car Parking | Floor {floor_level}/{total_floors}"},
            ]
            st.dataframe(pd.DataFrame(breakdown_data), hide_index=True, use_container_width=True)

    with tab2:
        st.subheader("📈 Regression Model Performance Comparison")
        if metrics and "cv_results" in metrics:
            cv_df = pd.DataFrame(metrics["cv_results"])
            st.dataframe(
                cv_df.style.highlight_max(subset=["R2 Score"], color="#D1FAE5")
                .highlight_min(subset=["MAE (Lakhs)", "RMSE (Lakhs)"], color="#D1FAE5")
                .format({"R2 Score": "{:.4f}", "MAE (Lakhs)": "₹{:.2f}L", "RMSE (Lakhs)": "₹{:.2f}L"}),
                use_container_width=True,
            )

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            if metrics and "test_metrics" in metrics:
                tm = metrics["test_metrics"]
                st.metric("Test R² Score", f"{tm['r2_score']:.4f}", help="Fraction of price variance explained by model")
                st.metric("Test MAE", f"₹{tm['mae_lakhs']:.2f} Lakhs", help="Average absolute estimation error")
                st.metric("Test MAPE", f"{tm['mape_pct']:.2f}%", help="Mean percentage error across all price segments")

        with col_m2:
            st.subheader("Top Predictive Price Drivers (XGBoost)")
            if feat_importances:
                top_feats = list(feat_importances.items())[:10]
                feat_df = pd.DataFrame(top_feats, columns=["Feature", "Importance"]).sort_values(by="Importance", ascending=True)
                fig_imp = px.bar(
                    feat_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Feature Importance in Property Pricing",
                    color="Importance",
                    color_continuous_scale="Teal",
                )
                fig_imp.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig_imp, use_container_width=True)

    with tab3:
        st.subheader("📁 Batch Property Portfolio Valuation")
        uploaded_file = st.file_uploader("Upload CSV containing real estate listings", type=["csv"], key="housing_csv")
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded {len(batch_df)} property records.")
            if st.button("Run Batch Valuation"):
                with st.spinner("Calculating property valuations..."):
                    try:
                        batch_df = predict_batch(batch_df)
                    except InvalidPropertyError as e:
                        st.error(f"Valuation failed: {e}")
                        st.stop()
                    st.session_state["batch_results"] = batch_df
                    st.success("Valuations Computed Successfully!")

            if "batch_results" in st.session_state:
                res_df = st.session_state["batch_results"]
                st.dataframe(
                    res_df[
                        [
                            "Formatted_Price",
                            "Predicted_Price_Lakhs",
                            "Low_Estimate_Lakhs",
                            "High_Estimate_Lakhs",
                            "Price_Per_Sqft",
                            "Extrapolated",
                            "Location",
                            "Area_sqft",
                            "Bedrooms",
                        ]
                    ].head(20)
                )

                csv = res_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Enriched Valuations CSV", csv, "house_prices_predicted.csv", "text/csv")


if __name__ == "__main__":
    main()
