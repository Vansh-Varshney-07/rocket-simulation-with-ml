from tensorflow.keras import layers


def encode(x, width):
    if width % 4:
        raise ValueError("Width must be divisible by four")
    x = layers.Dense(width)(x)
    x = Position()(x)
    for _ in range(2):
        attention = layers.MultiHeadAttention(4, width // 4)(x, x)
        x = layers.LayerNormalization(epsilon=1e-5)(x + attention)
        ff = layers.Dense(2 * width, activation="gelu")(x)
        x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width)(ff))
    return x[:, -1, :]


class Position(layers.Layer):
    def build(self, shape):
        self.position = self.add_weight(shape=(1, *shape[1:]), initializer="random_normal")

    def call(self, x):
        return x + self.position
