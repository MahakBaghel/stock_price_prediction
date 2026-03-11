import pickle
import pandas as pd

# Load trained model
modelObject = pickle.load(open(r"D:\stock_price_project-1\Dataset\data (2).csv", "rb"))

# Create sample input data
sample = pd.DataFrame(
    [[100, 110, 95, 105, 50000]],
    columns=["open_value", "high_value", "low_value", "last_value", "turnover"]
)

# Make prediction
prediction = modelObject.predict(sample)

print("Predicted Next Day Stock Price:", prediction[0])