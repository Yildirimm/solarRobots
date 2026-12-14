# Solar-Panel Mounting with a Simulated Robot Arm

A 2-week embodied AI sprint: a simulated robot arm places a flat block onto a fixed rail target in MuJoCo, framed as a simplified solar-panel mounting task. The project compares three approaches on the same task.



## Task

The arm picks up a flat block (the "panel") from a randomized position and places it on a fixed rail target.

**Success criterion:** the block ends within **1 cm** and **10°** of the target pose.

This is an abstraction of panel mounting. It does not model panel size, flexibility, wind, clamping or wiring.

## Approaches

| Method | Description | Observations |
|---|---|---|
| Scripted baseline | Hand-written pick-and-place | Ground-truth object poses from the simulator |
| ACT | Imitation learning from demonstrations | To be decided |
| SmolVLA (fine-tuned) | Vision-language-action model, about 450M parameters | Camera images, robot state, language instruction |

The scripted baseline uses privileged simulator state (no learned perception), so compare it with the learned policies with that in mind.

## Results

| Method | Success rate | Mean position error (cm) | Mean angle error (°) | Episodes |
|---|---|---|---|---|
| Scripted baseline | TBD | TBD | TBD | TBD |
| ACT | TBD | TBD | TBD | TBD |
| SmolVLA (fine-tuned) | TBD | TBD | TBD | TBD |

All methods will be evaluated on the same set of randomized starting positions (fixed seeds).

## Setup

**Hardware:** NVIDIA RTX 3060 (12 GB). **Software:** Python 3.12 or newer.

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge
pip install mujoco "lerobot[pusht,diffusion,evaluation]"

# Check that PyTorch sees the GPU
python -c "import torch; print(torch.cuda.is_available())"
```

### Smoke test: pretrained policy in simulation

```bash
lerobot-eval \
  --policy.path=lerobot/diffusion_pusht \
  --env.type=pusht \
  --eval.batch_size=1 \
  --eval.n_episodes=2 \
  --policy.device=cuda
```

## Demo

Videos will be added once the baseline runs.

## Limitations and future work

- Simulation only, with no sim-to-real transfer
- Single object and a fixed target
- Future feature: Franka arm support (using the MuJoCo Menagerie model)
- Possible extensions: π0 or OpenVLA inference, randomized rail pose, learned perception
