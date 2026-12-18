
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle

from flask import Flask, render_template, request

app = Flask(__name__)

# Load Preprocessing
with open("preprocessing.pkl", "rb") as f:
    data = pickle.load(f)

scaler = data["scaler"]
columns = data["columns"]
categories = data["categories"]
classes = data["classes"]

# Load ANN Weights
saved = np.load("model_weights.npz")

w1 = tf.constant(saved["w1"], dtype=tf.float32)
w2 = tf.constant(saved["w2"], dtype=tf.float32)
w3 = tf.constant(saved["w3"], dtype=tf.float32)

b1 = tf.constant(saved["b1"], dtype=tf.float32)
b2 = tf.constant(saved["b2"], dtype=tf.float32)
b3 = tf.constant(saved["b3"], dtype=tf.float32)

# Prediction Function
def predict_mushroom(X):

    h1 = tf.nn.relu(tf.matmul(X, w1) + b1)
    h2 = tf.nn.relu(tf.matmul(h1, w2) + b2)

    output = tf.matmul(h2, w3) + b3

    probability = float(tf.sigmoid(output).numpy()[0][0])

    prediction = int(probability >= 0.5)

    result = classes[prediction]

    confidence = probability if prediction == 1 else 1 - probability

    return result, round(confidence * 100, 2)


# Home Page
@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    error = None

    if request.method == "POST":

        try:
            user_data = {}

            for col, values in categories.items():

                value = request.form.get(col, "")

                if value not in values:
                    raise ValueError("Please select a valid value for every feature.")

                user_data[col] = value

            input_df = pd.DataFrame([user_data])

            input_df = pd.get_dummies(input_df, dtype=int)

            input_df = input_df.reindex(
                columns=columns, fill_value=0
            )

            input_scaled = scaler.transform(input_df)

            input_tensor = tf.convert_to_tensor(
                input_scaled, dtype=tf.float32
            )

            result, probability = predict_mushroom(input_tensor)

        except ValueError as e:
            error = str(e)

        except Exception:
            error = "Unable to make prediction. Please try again."

    return render_template(
        "index.html",
        categories=categories,
        result=result,
        probability=probability,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
