# main.py
"""
The main event! 🎉
This script brings everything together to train and evaluate our plant species classifier.
"""
import tensorflow as tf
from sklearn.metrics import accuracy_score

# Summoning our custom-built helper modules.
import config
import data_processor
import model_builder

def main():
    """The grand plan for training our model."""
    print("Loading and preparing the data... 🌱")
    train, val, test = data_processor.load_and_split_data(config.DATA_PATH)
    y_train, y_val, y_test = data_processor.separate_labels(train, val, test)
    train_norm, val_norm, test_norm = data_processor.normalize_features(train, val, test)
    
    print("Constructing the neural network brain...")
    model = model_builder.build_model(input_shape=len(train.columns))
    
    print(model.summary())
    
    print("\nTime to start training! This could take a while, so maybe grab a coffee.")
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    model.fit(
        train_norm, 
        y_train - 1,  # Subtracting 1 because labels are 1-100, but softmax expects 0-99
        epochs=200, 
        validation_data=(val_norm, y_val - 1),
        verbose=1
    )
    
    print("\nTraining complete! Evaluating the model on the test set...")
    loss, accuracy = model.evaluate(test_norm, y_test - 1, batch_size=len(test_norm))
    
    print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Final Test Loss: {loss:.4f}")

# This ensures our script runs when we tell it to. It's the "on" switch!
if __name__ == "__main__":
    main()