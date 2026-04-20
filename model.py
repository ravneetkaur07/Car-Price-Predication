import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib          

# Load dataset
df = pd.read_csv('Cleaned_car_data.csv')  # <-- Replace with your actual dataset filename

# Example preprocessing (adjust based on your dataset)
df = df[['Year', 'Kms_Driven', 'Company', 'model' , 'Fuel_Type', 'Price']]
df = pd.get_dummies(df, drop_first=True) # One-hot encode categorical columns (Encode categorical features for training)

# Features & target
X = df.drop('Price', axis=1)
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)


# Save model
joblib.dump(model, 'car_price_model.pkl')
joblib.dump(X.columns, 'model_columns.pkl')  # Save column structure for Flask use

print("Model trained and saved as car_price_model.pkl")
