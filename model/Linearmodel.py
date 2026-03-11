'''Dataset
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Train Test Split
   ↓
Pipeline Creation
   ↓
Linear Regression Training
   ↓
Model Evaluation
   ↓
Save Model (Pickle)
   ↓
Streamlit App
   ↓
Deploy Online
'''

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import pickle


df = pd.read_csv(r"D:\stock_price_project-1\Dataset\data (2).csv")


#removing unnecessary column
df = df[[
    "open_value",
    "high_value",
    "low_value",
    "last_value",
    "turnover"
]]

print(df.isnull().sum())

#recover null values
df['open_value'] = df['open_value'].fillna(df['open_value'].mean())
df['high_value'] = df['high_value'].fillna(df['high_value'].mean())
df['low_value'] = df['low_value'].fillna(df['low_value'].mean())
df['last_value'] = df['last_value'].fillna(df['last_value'].mean())

#add column for next day stock-price 
df["next_day_price"] = df["last_value"].shift(-1)

df.dropna(inplace=True)

#distribute in x axis and y
X = df[[
    "open_value",
    "high_value",
    "low_value",
    "last_value",
    "turnover"
]]

y = df["next_day_price"]

#train-test-split
x_train,x_test,y_train,y_test =train_test_split(X,y,test_size=0.2,random_state=42)

#using pipeline
pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("model",LinearRegression())
])
#train model
pipeline.fit(x_train,y_train)

#predict the value
pred = pipeline.predict(x_test)

print(r2_score(y_test, pred))

#save model
pickle.dump(pipeline, open("stock_price.pkl", "wb"))
