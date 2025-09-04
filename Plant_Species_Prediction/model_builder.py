# model_builder.py
"""
The architect's office.
This is where we design the brain of our operation: the neural network.
"""
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

def build_model(input_shape):
    """Builds and returns our deep neural network model."""
    inputs = Input(shape=(input_shape,))

    x = Dense(512, activation='relu')(inputs)
    x = Dense(512, activation='relu')(x)
    x = Dense(256, activation='relu')(x)
    x = Dense(256, activation='relu')(x)
    x = Dense(128, activation='relu')(x)
    x = Dense(128, activation='relu')(x)

    outputs = Dense(100, activation='softmax')(x)

    # Putting it all together into a final model.
    model = Model(inputs=inputs, outputs=outputs)
    
    return model