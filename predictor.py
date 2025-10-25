import pandas as pd  
import numpy as np   
from sklearn.model_selection import train_test_split  
from sklearn.tree import DecisionTreeRegressor        
from sklearn.metrics import mean_squared_error          


# LOADING THE DATA
print("--- Loading Data ---")
try:
    df = pd.read_csv('housing_data.csv')
    print("Dataset loaded successfully!")
    print(df.head()) 
except FileNotFoundError:
    print("Error: 'housing_data.csv' not found.")
    exit() 

# PREPARING THE DATA
print("\n--- Preparing Data ---")
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'YearBuilt']
target = 'SalePrice'
df_clean = df[features + [target]].copy()
print(df_clean.head())
df_clean.dropna(inplace=True)
print("Data cleaned. Kept relevant columns and removed rows with missing values.")


# SPLIT DATA INTO TRAINING AND TESTING SETS
print("\n--- Splitting Data ---")
X = df_clean[features]
y = df_clean[target]
# Splits the data 80% to training and 20% to testing.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split complete: {X_train.shape[0]} rows for training, {X_test.shape[0]} rows for testing.")


# CREATE AND TRAIN THE DECISION TREE MODEL
print("\n--- Training the Model ---")
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)
print("Model training complete!")


# EVALUATE THE MODEL
print("\n--- Evaluating the Model ---")
y_pred = model.predict(X_test)
# To Calculate the Root Mean Squared Error (RMSE).
mse = mean_squared_error(y_test, y_pred) 
rmse = np.sqrt(mse)                     
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print("This means the model's predictions are on average.")
# To Compare actual prices to predicted ones.
print("\n--- Sample of Predictions vs. Actual Prices ---")
comparison_df = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
print(comparison_df.head())