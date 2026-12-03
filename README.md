# CrossQ and Cross3B

This package contains a runnable CrossQ baseline and the Cross3B experimental
implementation. The CrossQ/SBX source is vendored in `third_party/CrossQ`;
Cross3B is in `cross3b/`.

When downloaded from the GitHub repository, extract `crossq-3b-source.zip`
and use the `github-package/` directory as the project root. The commands
below assume the current working directory is that project root.

## Requirements

- Python 3.11 (tested with Python 3.11.5)
- Linux is recommended; MuJoCo environments require a working MuJoCo runtime.
- For GPU training, use an NVIDIA GPU and a compatible CUDA 12 runtime.

Create and activate a virtual environment, then install one requirements file:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For CPU:

```bash
python -m pip install -r requirements-cpu.txt
```

For NVIDIA GPU, install the matching JAX CUDA 12 wheel first, then the
project dependencies:

```bash
python -m pip install "jax[cuda12_pip]==0.4.19" \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
python -m pip install -r requirements-gpu.txt
```

The GPU JAX wheel requires a compatible NVIDIA driver and CUDA libraries.
GPU visibility and library paths depend on the host machine; configure those
for your system rather than relying on machine-specific paths.

## Train

Run one CrossQ or Cross3B experiment:

```bash
python run_experiment.py \
  --algo crossq \
  --env Hopper-v4 \
  --seed 0 \
  --timesteps 1000000 \
  --eval-freq 10000
```

```bash
python run_experiment.py \
  --algo cross3b \
  --cross3b-variant post_update_eval \
  --env Hopper-v4 \
  --seed 0 \
  --timesteps 1000000 \
  --eval-freq 10000
```

For GPU runs, set the JAX platform and disable preallocation as appropriate
for the host:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python run_experiment.py --algo cross3b --env Hopper-v4
```

Run a comparison matrix:

```bash
python run_matrix.py \
  --algos crossq cross3b \
  --envs Hopper-v4 Walker2d-v4 \
  --seeds 0 1 2 \
  --timesteps 1000000 \
  --eval-freq 10000
```

By default, runs are saved under `runs/`. The training entry point writes a
configuration, evaluation history, summary, and actor checkpoint for each
run. Generated results and checkpoints are intentionally not included in
this source repository.

## Evaluate and inspect results

```bash
python evaluate_checkpoint.py runs/<run-name> --episodes 10
python aggregate_results.py runs/<matrix-name>
python plot_results.py runs/<matrix-name>
python progress.py runs/<matrix-name>
```

Render a saved policy when a display/offscreen rendering backend is available:

```bash
python render_policy.py runs/<run-name>
```

Basic implementation checks:

```bash
python smoke_cross3b.py
python verify_gradient_boundaries.py
```

## Implementation notes

- `crossq` uses the vendored CrossQ implementation.
- `cross3b` uses the `post_update_eval` variant by default.
- Other supported Cross3B variants and training options are listed by
  `python run_experiment.py --help`.

The vendored CrossQ code retains its upstream license and notices in
`third_party/CrossQ/LICENSE` and `third_party/CrossQ/NOTICE`.
