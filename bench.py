import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import psutil
import torch
from torch.distributions import Categorical

import models
from lander import Lander
from report import report


def initial(env, history, seed=None):
    state = np.zeros((history, 7), np.float32)
    state[-1] = env.reset(seed=seed)[0]
    return state


def advance(env, state, action):
    obs, reward, end, limit, info = env.step(action)
    return np.vstack((state[1:], obs)), reward, end or limit, info["success"]


def predict(net, x):
    logits, values = net(x)
    if logits.shape != (len(x), 6) or values.shape != (len(x),):
        raise ValueError("Check models.py output dimensions")
    return Categorical(logits=logits), values


def update(net, optimizer, env, state, cfg):
    device = cfg.device
    samples = []
    with torch.no_grad():
        for _ in range(cfg.rollout):
            dist, value = predict(net, torch.tensor(state[None], device=device))
            action = dist.sample()
            nxt, reward, done, _ = advance(env, state, action.item())
            samples.append((state, action.item(), dist.log_prob(action).item(), value.item(), reward, done))
            state = initial(env, cfg.history) if done else nxt
        bootstrap = predict(net, torch.tensor(state[None], device=device))[1].item()

    states, actions, logs, values, rewards, dones = zip(*samples)
    gae = 0
    advantages = np.zeros(len(samples), np.float32)
    for i in reversed(range(len(samples))):
        delta = rewards[i] + .99*(1-dones[i])*bootstrap - values[i]
        gae = delta + .99*.95*(1-dones[i])*gae
        advantages[i] = gae
        bootstrap = values[i]
    x, a, old, adv, ret = [torch.as_tensor(z, device=device) for z in
                           (np.stack(states), actions, logs, advantages,
                            advantages + np.array(values, np.float32))]
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(samples), device=device).split(64):
            if hasattr(net, "train_batch"):
                net.train_batch(*(z[idx].numpy() for z in (x, a, old, adv, ret)))
                continue
            dist, v = predict(net, x[idx])
            ratio = (dist.log_prob(a[idx])-old[idx]).exp()
            policy = torch.minimum(ratio*adv[idx], ratio.clamp(.8, 1.2)*adv[idx])
            loss = -policy.mean() + .5*(v-ret[idx]).square().mean() - .01*dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
    return state


@torch.inference_mode()
def evaluate(net, name, seed, cfg, step, seconds, writer, split):
    env = Lander(cfg.partial, split == "shift")
    base = dict(validation=1000000, test=2000000, shift=3000000)[split]
    for episode in range(cfg.episodes):
        rng = np.random.default_rng([seed, base, episode])
        state = initial(env, cfg.history, base+episode)
        total = latency = 0.
        while True:
            start = clock()
            if net is None:
                action = int(rng.integers(6)) if name == "Random" else 0
            else:
                x = torch.tensor(state[None], device=cfg.device)
                action = predict(net, x)[0].probs.argmax().item()
            latency += clock()-start
            state, reward, done, success = advance(env, state, action)
            total += reward
            if done:
                break
        writer.writerow([name, seed, step, split, base+episode, total, int(success), env.t,
                         1-env.fuel, abs(env.x), abs(env.w), seconds, latency*1000/env.t,
                         psutil.Process().memory_info().rss/2**20,
                         torch.cuda.max_memory_allocated()/2**20 if cfg.device=="cuda" else "",
                         net.model.count_params() if hasattr(net, "train_batch") else
                         sum(p.numel() for p in net.parameters()) if net is not None else 0])


def run(cfg):
    names = ["Random","Coast"] if cfg.demo else cfg.models
    root = Path(cfg.out)
    root.mkdir(parents=True, exist_ok=False)
    (root/"config.json").write_text(json.dumps(dict(vars(cfg), torch=torch.__version__,
        platform=platform.platform(), python=platform.python_version()), indent=2))
    with (root/"episodes.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow("model seed steps split scenario reward success length fuel error speed seconds ms rss vram params".split())
        for name in names:
            for seed in cfg.seeds:
                print(name, seed, flush=True)
                torch.manual_seed(seed)
                np.random.seed(seed)
                if cfg.device=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                net = None
                if not cfg.demo and models.BACKENDS[name] == "tensorflow":
                    from tf_policy import Policy
                    net = Policy(name, cfg, seed)
                    optimizer = net.optimizer
                elif not cfg.demo:
                    net = models.build(name, cfg.history, 7, 6, cfg.width).to(cfg.device)
                    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
                    net.eval()
                env = Lander(cfg.partial)
                state = initial(env, cfg.history, seed)
                elapsed = 0
                rounds = 0 if cfg.demo else cfg.updates
                for i in range(rounds+1):
                    if i:
                        start = clock()
                        state = update(net, optimizer, env, state, cfg)
                        if cfg.device=="cuda":
                            torch.cuda.synchronize()
                        elapsed += clock()-start
                    if i%cfg.interval and i!=rounds:
                        continue
                    step = i*cfg.rollout
                    if hasattr(net, "train_batch"):
                        net.model.save_weights(root/f"{name}-{seed}-{step}.weights.h5")
                    elif net is not None:
                        torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                                        steps=step), root/f"{name}-{seed}-{step}.pt")
                    for split in (["validation","test","shift"] if i==rounds else ["validation"]):
                        evaluate(net, name, seed, cfg, step, elapsed, writer, split)
                    fp.flush()
    report(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--models", nargs="+", choices=models.ARCHITECTURES, default=models.ARCHITECTURES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11,22,33,44,55])
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--lr", type=float, default=.0003)
    for key, value in dict(history=16, width=64, rollout=1024, updates=100,
                           interval=5, epochs=4, episodes=40).items():
        parser.add_argument("--"+key, type=int, default=value)
    args = parser.parse_args()
    args.backend = "mixed"
    if any(models.BACKENDS[n]=="tensorflow" for n in args.models) and args.device != "cpu":
        parser.error("TensorFlow uses the shared CPU sampler")
    if min(args.history,args.width,args.rollout,args.updates,args.interval,args.epochs,args.episodes,args.lr)<=0:
        parser.error("Budgets and learning rate must be positive")
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.models))!=len(args.models):
        parser.error("Duplicate seeds or models")
    torch.set_num_threads(1)
    run(args)
