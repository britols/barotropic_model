import argparse
import fcntl
from functools import partial
import hashlib
from importlib import import_module
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

from .namelist import read_namelist, validate_case
from .sphere import Sphere
from .solver import Solver
from .topography import load_etopo


def named_function(folder, group):
    parameters = group.copy()
    name = parameters.pop("name")
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"Expected a simple function name in {folder}: {name!r}")
    module = import_module(f"INPUT.{folder}.{name}")
    return partial(getattr(module, name), **parameters), Path(module.__file__)


def run_case(path, resume_steps=None):
    if not path.name.startswith("input.nml.") or not path.name[10:].strip("."):
        raise ValueError("Expected input.nml.CASE_NAME")
    case = path.parent / "CASE" / path.name[10:]
    config = read_namelist(path)
    validate_case(config)
    settings = config["run"]
    steps = settings["steps"] if resume_steps is None else resume_steps
    cadence = settings["output_every_steps"]
    if any(type(n) is not int or n < 1 for n in (steps, cadence)):
        raise ValueError("steps and output_every_steps must be positive integers")
    rng = np.random.default_rng(settings["seed"])
    profile, profile_file = named_function("profiles", config["theta_equilibrium"])
    sphere = Sphere(**config["grid"], background=config["background"], profile=profile)
    formulas = [profile_file]
    if config["forcing"]["name"] == "none":
        def forcing():
            return 0.0
    else:
        setup, source = named_function("forcing", config["forcing"])
        formulas.append(source)
        forcing = setup(sphere, rng)

    topo = config["topography"]
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for source in formulas:
        signature.update(source.read_bytes())
    if topo["enabled"]:
        elevation = path.parent / topo["elevation_file"]
        signature.update(elevation.read_bytes())
        sphere.set_topography(load_etopo(elevation), H=topo["layer_depth_m"],
                              smoothing=topo["smoothing"], land_only=topo["land_only"])
    solver = Solver(sphere, forcing, timestep_s=settings["timestep_s"],
                    robert_filter=settings["robert_filter"], ramp_days=topo["ramp_days"],
                    **config["vorticity"], **config["advection_diffusion"], **config["diffusion"])

    case.parent.mkdir(exist_ok=True)
    if resume_steps is None:
        if case.exists():
            raise FileExistsError(f"{case} already exists. Use --resume STEPS to extend it.")
        parent = case.parent
    else:
        with np.load(case / "restart.npz", allow_pickle=False) as saved:
            if saved["signature"].item() != signature.hexdigest():
                raise ValueError("Case settings or input data changed since the restart")
            solver.step = int(saved["step"])
            solver.previous = saved["previous"]
            solver.current = saved["current"]
            rng.bit_generator.state = json.loads(saved["rng"].item())
        parent = case

    start = solver.step
    history = solver.integrate_dynamics(steps, cadence)
    filename = f"{case.name}.nc"
    with TemporaryDirectory(dir=parent) as temporary:
        staging = Path(temporary)
        np.savez(staging / "restart.npz", step=solver.step, previous=solver.previous,
                 current=solver.current, signature=signature.hexdigest(),
                 rng=json.dumps(rng.bit_generator.state))
        if resume_steps is None:
            history.to_netcdf(staging / filename)
            shutil.copy2(path, staging / path.name)
            for source in formulas:
                directory = staging / "INPUT" / source.parent.name
                directory.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, directory)
            staging.rename(case)
        else:
            with (case / path.name).open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with np.load(case / "restart.npz") as latest:
                    if int(latest["step"]) != start:
                        raise RuntimeError("Case advanced during this run")
                with xr.open_dataset(case / filename) as existing:
                    # A previous interruption could have published history just
                    # before publishing its checkpoint. Replay from that checkpoint.
                    prior = existing.sel(time=slice(None, start * solver.dt))
                    if history is not None or prior.sizes["time"] != existing.sizes["time"]:
                        combined = prior if history is None else xr.concat(
                            [prior, history], dim="time", data_vars="minimal",
                            coords="minimal", join="exact")
                        combined.to_netcdf(staging / filename)
                if (staging / filename).exists():
                    (staging / filename).replace(case / filename)
                (staging / "restart.npz").replace(case / "restart.npz")
    print(f"{case}: completed steps {start + 1} through {solver.step}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", type=Path)
    parser.add_argument("--resume", type=int, metavar="STEPS", help="advance an existing case by STEPS")
    args = parser.parse_args()
    run_case(args.namelist.resolve(), args.resume)


if __name__ == "__main__":
    main()
