"""Export greedy checkpoint episodes for the offline comparison page."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import models
from bench import initial, advance
from lander import Lander


def probe(net, name):
    """Extract actual layer outputs from the same forward pass as the decisions."""
    if models.BACKENDS[name] == 'tensorflow':
        import tensorflow as tf
        kind = 'GRU' if name == 'GRU' else 'LayerNormalization'
        taps = [l.output for l in net.model.layers if type(l).__name__ == kind]
        if name == 'Transformer':
            taps = taps[1::2]
        reader = tf.keras.Model(net.model.inputs[0], [*net.model.outputs, *taps])
        @tf.function
        def forward(x):
            return reader(x, training=False)
        def read(x):
            return [torch.from_numpy(t.numpy()) for t in forward(x)]
        return read

    def read(x):
        z = torch.from_numpy(x)
        hidden = []
        if name == 'MLP':
            for layer in net.encoder.layers:
                z = layer(z)
                if isinstance(layer, torch.nn.Tanh):
                    hidden.append(z)
        else:
            _, (h, _) = net.encoder.layers(z)
            hidden = list(h)
            z = h[-1]
        return [net.actor(z), net.critic(z).squeeze(-1), *hidden]
    return read


@torch.inference_mode()
def record(root):
    cfg = SimpleNamespace(**json.loads((root/'config.json').read_text()))
    for name in cfg.models:
        tf = models.BACKENDS[name] == 'tensorflow'
        suffix = '.weights.h5' if tf else '.pt'
        for seed in cfg.seeds:
            paths = sorted(root.glob(f'{name}-{seed}-*{suffix}'),
                           key=lambda p: int(p.name.split('-')[2].split('.')[0]))
            if not paths:
                continue
            if tf:
                from tf_policy import Policy
                net = Policy(name, cfg, seed)
            else:
                net = models.build(name, cfg.history, 7, 6, cfg.width).eval()
            for path in [paths[-1]]:
                print(path, flush=True)
                if tf:
                    net.model.load_weights(path)
                else:
                    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
                read = probe(net, name)
                envs = [Lander(cfg.partial, i>=8) for i in range(16)]
                states = [initial(e, cfg.history, (3000000 if i>=8 else 2000000)+i%8)
                          for i,e in enumerate(envs)]
                def frame(e, action=-1, reward=0, status=''):
                    return [e.x,e.y,e.w,e.angle,e.fuel,action,reward,status]
                tracks = [[frame(e)] for e in envs]
                while any(not t[-1][-1] for t in tracks):
                    logits, values, *layers = read(np.stack(states))
                    probs = logits.softmax(1)
                    actions = probs.argmax(1).tolist()
                    for i,(e,t,a) in enumerate(zip(envs,tracks,actions)):
                        if t[-1][-1]:
                            continue
                        vectors = [states[i][-1].tolist(),
                                   *[v[i].reshape(-1, v.shape[-1])[-1,:7].tolist() for v in layers],
                                   probs[i].tolist()]
                        t[-1].extend([vectors, values[i].item(), a])
                        states[i], r, done, ok = advance(e,states[i],a)
                        status = ('Landed' if ok else 'Failed') if done else ''
                        t.append(frame(e,a,t[-1][6]+r,status))
                yield dict(model=name,backend='TensorFlow' if tf else 'PyTorch',
                           seed=seed,step=int(path.name.split('-')[2].split('.')[0]),
                           run=root.name, tracks=tracks)


if __name__ == '__main__':
    torch.set_num_threads(1)
    roots = sys.argv[1:] or ['results/flight-'+n for n in models.ARCHITECTURES]
    data = [item for root in roots for item in record(Path(root))]
    if not data:
        raise ValueError("No checkpoints found")
    Path('flights.js').write_text('const flights = '+json.dumps(data)+';',encoding='utf8')
