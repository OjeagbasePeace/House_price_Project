import pandas as pd
import numpy as np

def generate_data(n_samples=1000):
    """
    Generates specific synthetic housing data.
    """
    np.random.seed(42)
    data = {
        'Size': np.random.randint(500, 3500, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'Location': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples),
        'Age': np.random.randint(0, 30, n_samples)
    }
    df = pd.DataFrame(data)
    
    # Simulate price: Base + Size*SqFt + Bedrooms*Val + Bathrooms*Val - Age*Depreciation + Location_Bonus + Noise
    base_price = 50000
    price = (base_price + 
             df['Size'] * 150 + 
             df['Bedrooms'] * 10000 + 
             df['Bathrooms'] * 5000 - 
             df['Age'] * 500 + 
             np.random.normal(0, 10000, n_samples))
    
    # Add location multiplier
    location_multiplier = {'Urban': 1.5, 'Suburban': 1.2, 'Rural': 1.0}
    price = price * df['Location'].map(location_multiplier)
    
    df['Price'] = price.astype(int)
    return df

def preprocess_data(df):
    """
    Preprocesses the data: encodes categorical variables, etc.
    Returns X (features) and y (target).
    """
    df_processed = df.copy()
    
    # Simple encoding for Location
    df_processed = pd.get_dummies(df_processed, columns=['Location'], drop_first=True)
    
    X = df_processed.drop('Price', axis=1)
    y = df_processed['Price']
    
    return X, y
