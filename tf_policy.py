"""TensorFlow PPO updates with the benchmark's shared CPU rollout sampler."""
import tensorflow as tf
import torch
import models


class Policy:
    def __init__(self, name, cfg, seed):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        self.model = models.build_tf(name, cfg.history, 7, 6, cfg.width)
        self.optimizer = tf.keras.optimizers.Adam(cfg.lr, epsilon=1e-8, global_clipnorm=.5)

    @tf.function(reduce_retracing=True)
    def infer(self, x):
        return self.model(x, training=False)

    def __call__(self, x):
        return tuple(torch.from_numpy(y.numpy()) for y in self.infer(x.numpy()))

    @tf.function(reduce_retracing=True)
    def train_batch(self, x, actions, old, adv, ret):
        with tf.GradientTape() as tape:
            logits, values = self.model(x, training=True)
            logs = tf.nn.log_softmax(logits)
            chosen = tf.gather(logs, actions, batch_dims=1)
            ratio = tf.exp(chosen - old)
            surrogate = tf.minimum(ratio * adv, tf.clip_by_value(ratio, .8, 1.2) * adv)
            entropy = -tf.reduce_sum(tf.exp(logs) * logs, axis=-1)
            loss = tf.reduce_mean(-surrogate + .5 * tf.square(values - ret) - .01 * entropy)
        variables = self.model.trainable_variables
        gradients = tape.gradient(loss, variables)
        self.optimizer.apply_gradients(
            (tf.debugging.check_numerics(g, "Invalid gradient"), v)
            for g, v in zip(gradients, variables))
