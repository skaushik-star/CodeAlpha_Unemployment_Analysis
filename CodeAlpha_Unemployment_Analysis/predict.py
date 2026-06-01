import os
import argparse
import pandas as pd
import numpy as np
from src.utils import load_artifact

def predict_unemployment(region, area, zone, employed, participation_rate, year, month, model_dir="models"):
    """Predict the estimated unemployment rate based on input characteristics."""
    # 1. Load saved model and preprocessor objects
    model = load_artifact(os.path.join(model_dir, "best_model.pkl"))
    preprocessor = load_artifact(os.path.join(model_dir, "preprocessor.pkl"))
    
    # 2. Structure inputs into a DataFrame matching original columns
    input_data = pd.DataFrame([{
        "Region": region,
        "Area": area,
        "Zone": zone,
        "Estimated Employed": employed,
        "Estimated Labour Participation Rate (%)": participation_rate,
        "Year": year,
        "Month": month
    }])
    
    # 3. Apply ColumnTransformer preprocessing (scales and encodes)
    transformed_data = preprocessor.transform(input_data)
    
    # Get column names
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_names = cat_encoder.get_feature_names_out(['Region', 'Area', 'Zone']).tolist()
    feature_names = ['Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Year', 'Month'] + encoded_cat_names
    
    transformed_df = pd.DataFrame(transformed_data, columns=feature_names)
    
    # 4. Run prediction
    predicted_rate = model.predict(transformed_df)[0]
    
    print("\n================ Prediction Results ================")
    print(f"Location: {region} ({area} Area, {zone} Zone)")
    print(f"Date: {month}/{year}")
    print(f"Labour Force: Employed={employed:,}, Participation Rate={participation_rate}%")
    print(f"Predicted Unemployment Rate: {predicted_rate:.2f}%")
    print("====================================================")
    
    return predicted_rate

def main():
    parser = argparse.ArgumentParser(description="Predict Estimated Unemployment Rate (%)")
    parser.add_argument("--region", type=str, help="State / Region (e.g., 'Andhra Pradesh')")
    parser.add_argument("--area", type=str, choices=["Rural", "Urban"], help="Rural or Urban Area")
    parser.add_argument("--zone", type=str, choices=["North", "South", "East", "West", "Northeast"], help="Geographic Zone")
    parser.add_argument("--employed", type=float, help="Estimated Employed Count")
    parser.add_argument("--participation", type=float, help="Estimated Labour Participation Rate (%)")
    parser.add_argument("--year", type=int, help="Year of prediction")
    parser.add_argument("--month", type=int, help="Month of prediction (1-12)")
    
    args = parser.parse_args()
    
    # Interactive mode if inputs are missing
    if None in [args.region, args.area, args.zone, args.employed, args.participation, args.year, args.month]:
        print("\n--- Unemployment Rate Predictor (Interactive Mode) ---")
        try:
            region = input("Enter State / Region (e.g. 'Andhra Pradesh'): ").strip()
            area = input("Enter Area (Rural/Urban): ").strip()
            zone = input("Enter Geographic Zone (North/South/East/West/Northeast): ").strip()
            employed = float(input("Enter Estimated Employed Count (e.g. 10000000): "))
            participation = float(input("Enter Labour Participation Rate (%) (e.g. 40.5): "))
            year = int(input("Enter Year (e.g. 2020): "))
            month = int(input("Enter Month (1-12): "))
            
            predict_unemployment(region, area, zone, employed, participation, year, month)
        except ValueError as e:
            print(f"Error: Invalid input format. Details: {e}")
    else:
        predict_unemployment(args.region, args.area, args.zone, args.employed, args.participation, args.year, args.month)

if __name__ == "__main__":
    main()
