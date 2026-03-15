import streamlit as st
import pandas as pd
from src.predict import TourismPredictor

# 1. Page Configuration
st.set_page_config(
    page_title="India Smart Tourism AI",
    page_icon="🇮🇳",
    layout="wide"
)

# 2. Initialize the Predictor (The logic we wrote in predict.py)
try:
    predictor = TourismPredictor()
except Exception as e:
    st.error(f"Error loading models: {e}. Did you run src/trainer.py first?")
    st.stop()

# 3. Sidebar - Information & Settings
st.sidebar.title("About the AI")
st.sidebar.info(
    "This AI model predicts the popularity level of Indian monuments "
    "based on historical footprint data (2019-2021)."
)

# 4. Main UI Header
st.title("🏛️ India Smart Tourism Predictor")
st.markdown("---")

# 5. User Input Section
col1, col2 = st.columns(2)

with col1:
    st.subheader("Destination Details")
    # Get the list of Circles from the encoder we saved
    circle_options = predictor.encoder.classes_
    selected_circle = st.selectbox("Select Tourism Circle (Region)", circle_options)
    
    visitors = st.number_input(
        "Enter Estimated Domestic Visitors", 
        min_value=0, 
        value=100000, 
        step=50000
    )

with col2:
    st.subheader("AI Analysis")
    if st.button("Predict Popularity Level", use_container_width=True):
        # Call the prediction function from src/predict.py
        result = predictor.predict_popularity(selected_circle, visitors)
        
        # Display Result
        st.write(f"### Predicted Level: **{result}**")
        
        if result == "Very High":
            st.warning("🔥 This region is expected to be very crowded. Plan ahead!")
        elif result == "High":
            st.info("📍 Significant tourist interest expected.")
        else:
            st.success("✅ This is a great time to visit for a peaceful experience.")

# 6. Data Insights Section (Optional but Professional)
st.markdown("---")
st.subheader("📊 Quick Insights from CSV")
df_display = pd.read_csv('data/processed_india_tourism.csv')

# Show a small table of the top monuments in the selected circle
filtered_df = df_display[df_display['Circle'] == selected_circle].nlargest(5, 'Total_Visitors_2019')
st.write(f"Top 5 Historical Monuments in **{selected_circle}**:")
st.dataframe(filtered_df[['Name of the Monument', 'Total_Visitors_2019', 'Popularity_Level']], use_container_width=True)