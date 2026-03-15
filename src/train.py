import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import os

def train_system():
    # 1. Load your processed data
    df = pd.read_csv('data/processed_india_tourism.csv')
    
    # 2. Encode the 'Circle' names into numbers
    le = LabelEncoder()
    df['Circle_ID'] = le.fit_transform(df['Circle'])
    
    # 3. Define Features (X) and Target (y)
    # We use Circle and 2019 Domestic stats to predict the Popularity Category
    X = df[['Circle_ID', 'Domestic-2019-20']]
    y = df['Popularity_Level']
    
    # 4. Train the Model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    
    # 5. Save everything to /models
    if not os.path.exists('models'): os.makedirs('models')
    joblib.dump(model, 'models/popularity_model.pkl')
    joblib.dump(le, 'models/circle_encoder.pkl')
    print("✅ Training Complete: Model and Encoder saved.")

if __name__ == "__main__":
    train_system()