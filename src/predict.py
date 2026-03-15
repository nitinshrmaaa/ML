import joblib
import pandas as pd
import os

class TourismPredictor:
    def __init__(self, model_path='models/popularity_model.pkl', encoder_path='models/circle_encoder.pkl'):
        # 1. Load the "Saved Brain" and the "Translator" (Encoder)
        if os.path.exists(model_path) and os.path.exists(encoder_path):
            self.model = joblib.load(model_path)
            self.encoder = joblib.load(encoder_path)
        else:
            raise FileNotFoundError("Model files not found. Please run train.py first.")

    def predict_popularity(self, circle_name, domestic_visitors):
        """
        Takes raw user input and returns a popularity prediction.
        """
        # 2. Transform the text 'Circle' name into the number the AI understands
        try:
            circle_id = self.encoder.transform([circle_name])[0]
        except ValueError:
            # Handle cases where the city name isn't in our original data
            return "Unknown Location"

        # 3. Format the input into a DataFrame or 2D array
        input_data = pd.DataFrame([[circle_id, domestic_visitors]], 
                                 columns=['Circle_ID', 'Domestic-2019-20'])

        # 4. Make the prediction
        prediction = self.model.predict(input_data)
        
        return prediction[0]

# Quick test area
if __name__ == "__main__":
    predictor = TourismPredictor()
    result = predictor.predict_popularity("Agra", 5000000)
    print(f"The predicted popularity for Agra is: {result}")