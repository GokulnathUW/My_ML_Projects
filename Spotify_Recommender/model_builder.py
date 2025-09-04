# model_builder.py
"""
The architect's room for our neural network.
Here, we design the brain that will classify our music.
"""
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense

def build_genre_classifier(input_shape):
    """Constructs our deep neural network for genre classification."""
    inputs = Input(shape=(input_shape,))
    
    x = Dense(128, activation='relu')(inputs)
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)
    
    outputs = Dense(15, activation='softmax')(x)
    
    # Let's assemble our model!
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    
    return model