
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


df = pd.read_csv("mushrooms.csv")


df.replace("?", np.nan, inplace=True)

for col in df.columns:
    df[col] = df[col].fillna(df[col].mode()[0])

X = df.drop("class", axis=1)
y = df["class"]

categories = {
    col: sorted(X[col].unique().tolist())
    for col in X.columns
}

X = pd.get_dummies(X, dtype=int)

encoder = LabelEncoder()
y = encoder.fit_transform(y)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)

tf.random.set_seed(42)

weights = [
    tf.Variable(tf.random.normal([X_train.shape[1], 64], stddev=0.1)),
    tf.Variable(tf.random.normal([64, 32], stddev=0.1)),
    tf.Variable(tf.random.normal([32, 1], stddev=0.1))
]

biases = [
    tf.Variable(tf.zeros([64])),
    tf.Variable(tf.zeros([32])),
    tf.Variable(tf.zeros([1]))
]


def predict(X):
    h1 = tf.nn.relu(tf.matmul(X, weights[0]) + biases[0])
    h2 = tf.nn.relu(tf.matmul(h1, weights[1]) + biases[1])
    return tf.matmul(h2, weights[2]) + biases[2]

optimizer = tf.optimizers.Adam(learning_rate=0.001)

for epoch in range(30):

    indices = np.random.permutation(len(X_train))

    for start in range(0, len(X_train), 32):

        batch = indices[start:start + 32]

        xb = tf.convert_to_tensor(X_train[batch])
        yb = tf.convert_to_tensor(
            y_train[batch].reshape(-1, 1).astype(np.float32)
        )

        with tf.GradientTape() as tape:

            output = predict(xb)

            loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=yb, logits=output
                )
            )

        variables = weights + biases
        gradients = tape.gradient(loss, variables)

        optimizer.apply_gradients(zip(gradients, variables))

    print("Epoch:", epoch + 1, "Loss:", loss.numpy())


np.savez(
    "model_weights.npz",
    w1=weights[0].numpy(),
    w2=weights[1].numpy(),
    w3=weights[2].numpy(),
    b1=biases[0].numpy(),
    b2=biases[1].numpy(),
    b3=biases[2].numpy()
)

with open("preprocessing.pkl", "wb") as f:
    pickle.dump({
        "scaler": scaler,
        "columns": X.columns.tolist(),
        "categories": categories,
        "classes": encoder.classes_.tolist()
    }, f)

print("Model Saved Successfully")
