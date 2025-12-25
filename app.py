from flask import Flask, request, render_template_string, send_from_directory
import pickle
import pandas as pd
import os

app = Flask(__name__)

model = pickle.load(open("house_price_model.pkl", "rb"))

with open("index.html", "r") as f:
    HTML_TEMPLATE = f.read()

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE, prediction_text="")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        location = request.form["location"]
        sqft = float(request.form["sqft"])
        bhk = int(request.form["bhk"])
        bath = int(request.form["bath"])

        input_df = pd.DataFrame([{
            "location": location,
            "total_sqft": sqft,
            "bath": bath,
            "bhk": bhk
        }])

        prediction = model.predict(input_df)[0]

        return render_template_string(
            HTML_TEMPLATE,
            prediction_text=f"Estimated Price: ₹ {round(prediction, 2)} Lakhs"
        )

    except Exception as e:
        return render_template_string(
            HTML_TEMPLATE,
            prediction_text="Error: Invalid input"
        )

@app.route("/style.css")
def style():
    return send_from_directory(os.getcwd(), "style.css")

if __name__ == "__main__":
    app.run(debug=True)
