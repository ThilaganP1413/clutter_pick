# clutter_pick_ur5e_mujoco

Sim-only reproduction of the core of **CODs** and **SRDONs**: a reinforcement-learning policy that
chooses *where* to suction-pick objects in a bin, from a top-down depth image alone. Built in MuJoCo
with a UR5e, as a hands-on way to learn deep RL.

**Pipeline:** depth image (256×256) → PPO policy → heatmap over a 128×128 action grid → pick point +
surface normal → ray-based suction check (training reward) → UR5e executes the pick (evaluation only;
the arm is never in the training loop).

## Quickstart
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt && pip install -e .
    python scripts/check_render.py          # headless sanity check
    python scripts/train.py --seed 0        # needs a committed (clean) tree

## References
- CODs: Cao, Zeng, Wu, ICRA 2022, https://arxiv.org/abs/2304.10108
- SRDONs: Cao, Zeng, Wu, ICRA 2023, https://arxiv.org/abs/2304.08703
- Dense Object Nets: Florence, Manuelli, Tedrake, CoRL 2018, https://arxiv.org/abs/1806.08756
- UR5e model: MuJoCo Menagerie (license in `assets/robots/ur5e/`)