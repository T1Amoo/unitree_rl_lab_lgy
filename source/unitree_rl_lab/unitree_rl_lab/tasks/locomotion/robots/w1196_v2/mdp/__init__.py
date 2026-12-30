"""Defer physics imports until a task accesses an MDP term after AppLauncher.

Unitree's pre-launch task discovery imports every package under robots. Importing
Isaac's MDP here eagerly would also break discovery for the existing V1 tasks.
"""

from importlib import import_module


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    modules = ["isaaclab.envs.mdp"] + [
        f"{__name__}.{part}"
        for part in ("commands", "curriculums", "observations", "rewards", "terminations")
    ]
    for module in modules:
        globals().update({key: value for key, value in vars(import_module(module)).items() if not key.startswith("_")})
    if name not in globals():
        raise AttributeError(name)
    return globals()[name]
