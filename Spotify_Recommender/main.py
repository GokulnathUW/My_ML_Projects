# main.py
"""
Welcome to the concert hall!
This is where we bring everything together to train our genre classifier.
"""
import pandas as pd
import tensorflow as tf

# Let's bring in our custom-built modules.
import config
import data_processor as dp
import model_builder

def main():
    """The main function to run our entire pipeline."""
    print("Loading and cleaning the music data...")
    data = dp.load_and_clean_data(config.DATA_PATH, config.COLUMNS_TO_DROP)
    data = dp.encode_labels(data)
    
    print("Splitting the data into train, validation, and test sets...")
    train, val, test = dp.split_data(data)
    
    y_train, y_val, y_test = dp.separate_labels(train, val, test)
    train_norm, val_norm, test_norm = dp.normalize_features(train, val, test)
    
    print("Building the neural network...")
    model = model_builder.build_genre_classifier(input_shape=len(train.columns))
    
    # Let's get a quick look at our model's architecture.
    print(model.summary())
    
    print("\nStarting the training process! This might take a bit, so feel free to jam out.")
    # Compiling the model with our chosen optimizer and loss function.
    model.compile(optimizer='adagrad', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Cue the training montage music!
    model.fit(
        train_norm, 
        y_train, 
        epochs=200, 
        validation_data=(val_norm, y_val),
        verbose=1
    )
    
    print("\nTraining complete! Time for the final performance on the test set...")
    # Let's see how our model does on data it's never seen before.
    loss, accuracy = model.evaluate(test_norm, y_test)
    
    print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Final Test Loss: {loss:.4f}")

# This line makes sure our script starts when we run it.
if __name__ == "__main__":
    main()