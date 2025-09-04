# main.py
"""
The ringmaster of the circus.
This script calls the shots, tells the other files what to do, and makes the magic happen.
"""
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras

# Let's bring in our custom-built helpers.
import config
import data_processor

def main():
    df = pd.read_csv(config.DATA_PATH, names=config.COLUMN_NAMES)
    features, target = data_processor.feature_engineer(df)
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.2)
    print("Peeking at the training data to get the secret stats for normalization...")

    # Shhh, don't tell the test data!
    train_stats = x_train[config.NORMALIZATION_COLS].agg(['mean', 'std'])

    # Applying the normalization to both sets.
    x_train = data_processor.normalize_features(x_train, train_stats)
    x_test = data_processor.normalize_features(x_test, train_stats)

    # Translating our data from Pandas-speak to TensorFlow-speak.
    x_train_tensor = tf.convert_to_tensor(x_train.values, dtype=tf.float32)
    y_train_tensor = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
    x_test_tensor = tf.convert_to_tensor(x_test.values, dtype=tf.float32)
    y_test_tensor = tf.convert_to_tensor(y_test.values, dtype=tf.float32)

    print("Building the brain of our operation...")
    # A simple but elegant neural network.
    model = keras.Sequential([
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='sgd', loss='binary_crossentropy', metrics=['accuracy'])

    print("Time for school! The model will now study the training data...")
    model.fit(x_train_tensor, y_train_tensor, epochs=10)

    loss, accuracy = model.evaluate(x_test_tensor, y_test_tensor)
    print(f"Test Accuracy: {accuracy:.4f} -- Not too shabby!")

if __name__ == "__main__":
    main()