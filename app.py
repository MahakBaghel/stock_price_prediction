from flask import Flask, request, render_template
import pickle
import numpy as np
import os
# create flask server
app = Flask(__name__)

# load trained model
model = pickle.load(open(r"D:\stock_price_project-1\model\stock_price.pkl","rb"))

# home page
@app.route("/home")
def home():
    return render_template("index.html")

# prediction route
@app.route("/predict", methods=["POST"])
def predict():
    open_value = float(request.form["open_value"])
    high_value = float(request.form["high_value"])
    low_value = float(request.form["low_value"])
    last_value = float(request.form["last_value"])
    turnover = float(request.form["turnover"])
    values = np.array([[open_value, high_value, low_value, last_value, turnover]])
    prediction = model.predict(values)
    return render_template("index.html",
                           prediction_text=f"Predicted Price: {prediction[0]}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
