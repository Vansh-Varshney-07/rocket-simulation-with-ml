# Landing Lab

Open [Policy explorer](compare.html) in a browser with viewer.js and flights.js alongside it. Use the model selector above the simulation. Changing models during playback keeps the clock running. Shorter episodes restart when the current step exceeds their length. Changing scenario resets time. A check mark identifies a successful episode. Play, scrub, or step forward with +1.

[Training graphs](results/flight-comparison/index.html) summarize four independent CPU runs. Each model had 49,152 environment interactions, one training seed (11), eight validation starts and sixteen held-out starts split between standard and shifted conditions. One seed cannot establish an architecture ranking. Wall time and latency include contention from concurrent runs and framework overhead.

| Model | Framework | Encoder |
| --- | --- | --- |
| MLP | PyTorch | 256, 128, 64 tanh units |
| LSTM | PyTorch | Two 64-unit layers |
| GRU | TensorFlow | Two 64-unit layers |
| Transformer | TensorFlow | Two 64-wide blocks with four heads and learned positions |

## Results at 49,152 steps

The Transformer landed on 3 of 8 standard starts and the MLP landed on 1. The LSTM and GRU recorded no successful landings. All four missed every shifted start. These are preliminary results from one seed. Short flights and low fuel consumption can reflect early crashes.

The curves and heatmap use validation episodes. The remaining outcome charts use held-out episodes. The Transformer reached 5 of 8 validation landings at 24,576 steps, then dropped to 3 at 36,864. The last checkpoint alone hides that variation.

| Learning and performance | Episode comparisons |
| --- | --- |
| ![Learning curves](graphs/learning.svg) | ![Validation success heatmap](graphs/heatmap.svg) |
| ![Cumulative distribution of test returns](graphs/cumulative.svg) | ![Standard return](graphs/return.svg) |
| ![Shifted return](graphs/shift.svg) | ![Horizontal error](graphs/offset.svg) |
| ![Vertical speed](graphs/speed.svg) | ![Fuel use versus return scatterplot](graphs/fuel.svg) |
| ![Episode length](graphs/duration.svg) | ![Decision latency](graphs/latency.svg) |
| ![Parameter count](graphs/size.svg) | ![Training time](graphs/training.svg) |

[Episode data](results/flight-comparison/episodes.csv) · [Summary statistics](results/flight-comparison/summary.csv)

Run `python graphs.py` to regenerate these figures. To interact with the training curves and replay, download or clone the repository and open the HTML files locally.

![Policy explorer preview](preview.png)

## Reading the diagram

Each frame shows the current input, the first seven outputs of each hidden layer and all six action probabilities. The encoder reads a zero-padded window of 16 observations. The MLP flattens that window. Sequence encoders show their last token. The Transformer shows each block after its second normalization. Lines illustrate activity between layers, not learned weight values. The value is the critic estimate. The highlighted action is the highest-probability choice. Final frames retain the last decision. The rocket illustration uses the simulated position and angle with a stylized scale. All units are dimensionless. These are offline replays, not ongoing training.

## Running experiments

The Python 3.12 environment is in .venv. To recreate it run `uv venv --python 3.12` then `uv pip install -r requirements.txt`. Use a fresh output path per run.

```powershell
.\.venv\Scripts\python -m unittest
.\.venv\Scripts\python bench.py --out results/new-run --seeds 11 --updates 48 --interval 12 --episodes 8
.\.venv\Scripts\python replay.py results/new-run
.\.venv\Scripts\python verify_replay.py
```

Use --models to select a subset. Framework routing is automatic. TensorFlow performs inference and PPO gradients with a shared PyTorch CPU rollout sampler. Use the CPU for mixed runs. Defaults without flags use five seeds and 102,400 steps per seed. study.py provides masked observation, history, width and learning-rate variants.

The default PPO settings are rollout 1,024, four epochs, minibatch size 64, discount 0.99, GAE 0.95, clip 0.2 and entropy weight 0.01. The simplified episode ends on contact, leaving the play area, excessive tilt or a 160-step timeout. The reward uses change in position, speed and tilt cost minus fuel spent and a terminal bonus or penalty. Only the final checkpoint sees the test starts.

Each run writes config.json, episodes.csv, summary.csv and index.html. PyTorch saves model and optimizer weights. TensorFlow saves .weights.h5 files. Use models.build or models.build_tf with the recorded dimensions to load weights. Historical smoke-test outputs predate the framework split.

Run replay.py with no arguments to rebuild flights.js from the four results/flight-<model> folders. It exports the latest available checkpoint per model and seed. verify_replay.py checks against eight logged scenarios per test split and needs complete runs with at least eight evaluations. combine.py rebuilds the linked comparison report for those four folders. Custom experiments keep their own reports.


