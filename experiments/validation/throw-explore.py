"""Tuning aid for the basket-throw level (Slurm only). Per task-phase basket position: pick a ball, carry it to the wind-up
pose facing the basket, find the swing duration whose held-ball ballistic landing distance peaks at the basket (the peak makes
the landing insensitive to the release tick), then release at every tick around the peak and print where the ball crossed
the rim plane and its status after settling. PYTHONPATH=src .venv/bin/python experiments/validation/throw-explore.py"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("throw_check", "experiments/validation/throw-check.py")
check = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0], "/tmp/throw-explore"] + sys.argv[1:]
spec.loader.exec_module(check)
gen = check.gen
for (distance, azimuth), basket in zip(gen.BASKETS, gen.POSITIONS):
    sim = check.make_sim(basket)
    check.pick(sim, "ball2")
    windup = check.carry(sim, check.pose(azimuth, check.WINDUP))
    peaks = {}
    for ticks in range(90, 221, 5):
        check.restore(sim, windup)
        path, touched = check.swing_record(sim, check.pose(azimuth, check.FOLLOW), ticks, "ball2")
        rows = [(k, *check.ballistic(p, v)) for k, (p, v, held) in enumerate(path) if held]
        peaks[ticks] = max(rows, key=lambda r: r[1])
    ticks = min(peaks, key=lambda t: abs(peaks[t][1] - distance))
    peak = peaks[ticks][0]
    print(f"basket {distance} m at {azimuth:+g} deg: peaks " + " ".join(f"{t}:{d:.3f}@{k}" for t, (k, d, _) in peaks.items()), flush=True)
    print(f"  chosen T={ticks}, peak tick {peak}, peak distance {peaks[ticks][1]:.3f}, azimuth {peaks[ticks][2]:+.2f}", flush=True)
    for release in range(max(1, peak - 40), min(ticks - check.OPEN_TICKS, peak + 31), 3):
        check.restore(sim, windup)
        crossing, touched, _, status = check.throw(sim, azimuth, ticks, release, "ball2", basket)
        print(f"  release {release}: crossing offset {None if crossing is None else crossing.round(3).tolist()} status {status} final {sim._data.xpos[check.body(sim, "ball2")].round(3).tolist()} speed {float(abs(sim._data.qvel[check.body(sim, "ball2") * 0 + sim._model.jnt_dofadr[sim._model.body_jntadr[check.body(sim, "ball2")]]:][:3]).max()):.3f} touched {sorted(touched)}", flush=True)
    sim.close()
