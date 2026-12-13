from tensorflow.keras import layers


def encode(x, width):
    x = layers.GRU(width, return_sequences=True)(x)
    return layers.GRU(width)(x)
