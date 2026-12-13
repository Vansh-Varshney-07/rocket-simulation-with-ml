from importlib import import_module
from torch import nn

ARCHITECTURES = ("MLP", "LSTM", "GRU", "Transformer")
BACKENDS = dict(zip(ARCHITECTURES, ("pytorch", "pytorch", "tensorflow", "tensorflow")))


class ActorCritic(nn.Module):
    def __init__(self, encoder, width, actions):
        super().__init__()
        self.encoder = encoder
        self.actor = nn.Linear(width, actions)
        self.critic = nn.Linear(width, 1)

    def forward(self, x):
        z = self.encoder(x)
        return self.actor(z), self.critic(z).squeeze(-1)


def build(name, history, features, actions, width):
    """Return a stateless torch.nn.Module with trainable actor and critic.

    Input float32 [batch, history, features], oldest first, zero left padding.
    Return raw logits [batch, actions] and values [batch]. Use the last token
    for sequence models and flatten the same history for the MLP.
    """
    encoder = import_module(f"architectures.{name.lower()}.pytorch").Encoder
    return ActorCritic(encoder(history, features, width), width, actions)


def build_tf(name, history, features, actions, width):
    from tensorflow import keras
    encode = import_module(f"architectures.{name.lower()}.tensorflow").encode
    inputs = keras.Input((history, features))
    z = encode(inputs, width)
    logits = keras.layers.Dense(actions, name="actor")(z)
    value = keras.layers.Dense(1, name="critic")(z)
    return keras.Model(inputs, [logits, keras.layers.Reshape(())(value)], name=name)
