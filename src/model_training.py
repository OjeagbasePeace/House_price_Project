import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import data_preprocessing

def train_model():
    # 1. Get data
    print("Generating data...")
    df = data_preprocessing.generate_data(n_samples=1000)
    
    # 2. Preprocess
    print("Preprocessing data...")
    X, y = data_preprocessing.preprocess_data(df)
    
    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train
    print("Training model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Performance:")
    print(f"MSE: {mse:.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    # 6. Save
    print("Saving model...")
    joblib.dump(model, 'models/price_model.pkl')
    # Save column names to ensure input consistency during inference
    joblib.dump(X.columns.tolist(), 'models/model_columns.pkl')
    print("Model saved to models/price_model.pkl")

if __name__ == "__main__":
    train_model()
