import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_excel("mlproject.xlsx")

# Convert categorical → numeric
df.replace({
    'yes': 1, 'no': 0,
    'furnished': 2,
    'semi-furnished': 1,
    'unfurnished': 0
}, inplace=True)

# ✅ USE ONLY 3 FEATURES (IMPORTANT FIX)
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)
t=model.predict(X_test)
print(t)
with open("house_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully")