# src/data_loader.py
import pandas as pd

def load_tourism_data():
    # Load the processed file
    df = pd.read_csv('data/processed_india_tourism.csv')
    
    # Selecting core features for the AI
    # We use visitors and circle (location) to predict popularity level
    features = ['Circle', 'Total_Visitors_2019', 'Popularity_Level']
    return df[features]