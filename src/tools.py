import os
import pandas as pd
from langchain_core.tools import tool

@tool
def search_places(destination: str, interests: list = None) -> list:
    """Mencari rekomendasi tempat wisata berdasarkan destinasi dari file CSV lokal."""
    csv_path = os.path.join("data", "fallback_places.csv")
    if not os.path.exists(csv_path):
        print(f"File tidak ditemukan di: {csv_path}")
        return []
    
    try:
        df = pd.read_csv(csv_path)
        # Filter berdasarkan destinasi (case-insensitive)
        filtered_df = df[df['city'].str.contains(destination, case=False, na=False)]
        return filtered_df.to_dict(orient="records")
    except Exception as e:
        print(f"Eror saat membaca CSV: {e}")
        return []