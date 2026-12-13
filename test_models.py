import unittest
import numpy as np
import torch
import models


class ArchitectureTests(unittest.TestCase):
    def test_pytorch(self):
        torch.set_num_threads(1)
        for name in models.ARCHITECTURES[:2]:
            with self.subTest(name=name):
                model = models.build(name, 16, 7, 6, 64)
                logits, values = model(torch.randn(3, 16, 7))
                self.assertEqual(tuple(logits.shape), (3, 6))
                self.assertEqual(tuple(values.shape), (3,))
                (logits.square().mean() + values.square().mean()).backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_tensorflow(self):
        import tensorflow as tf
        for name in models.ARCHITECTURES[2:]:
            with self.subTest(name=name):
                model = models.build_tf(name, 16, 7, 6, 64)
                with tf.GradientTape() as tape:
                    logits, values = model(tf.random.normal((3, 16, 7)))
                    loss = tf.reduce_mean(logits**2) + tf.reduce_mean(values**2)
                self.assertEqual(tuple(logits.shape), (3, 6))
                self.assertEqual(tuple(values.shape), (3,))
                for grad in tape.gradient(loss, model.trainable_variables):
                    self.assertTrue(np.isfinite(grad.numpy()).all())
