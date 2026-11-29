"""Wave 34 (user, 2026-11-29): real-time reference world vs lock-step, single factor.

Each real-time config is its level's wave 33 `control` config (the baseline Neon config, the lock-step arm; those runs are
the comparison) with only the reference world's clock changed: [simulation] realtime = true at 25 frames/s, timed actions
reply when they finish (realtime_reply = "finish"), and the agent's reconstruction world stays a lock-step world
(realtime_reconstruction = true). Name and accounting pool are relabelled; everything else is byte-identical. Cloth is
excluded: its physics runs at 0.55x real time (probe job 64627626); the four levels here run at 30-110x.
Run from the repository root: python experiments/configs/generate-realtime.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEVELS = {"latch-out": "batch-a", "hand-smooth-mesh": "batch-a", "marble-heavy-hint": "batch-b", "tetra-spring-k": "batch-b"}
REALTIME = 'realtime = true\nframe_rate = 25\nrealtime_reply = "finish"\nrealtime_reconstruction = true\n'
out = ROOT / "wave34-20261129"
out.mkdir(exist_ok=True)
for level, batch in LEVELS.items():
    text = (ROOT / "wave33-20261128" / batch / f"w33-{level}-control.toml").read_text()
    assert text.count("\n[simulation]\n") == 1 and "realtime" not in text, level
    text = text.replace("\n[simulation]\n", "\n[simulation]\n" + REALTIME)
    name = next(line for line in text.splitlines() if line.startswith("name = "))
    text = text.replace(name, f'name = "Wave 34 · {level} · real-time reference world (25 frames/s, replies on finish), lock-step reconstruction world"')
    pools = [line for line in text.splitlines() if line.startswith("cost_pool = ")]
    assert len(pools) == 1, level
    text = text.replace(pools[0], 'cost_pool = "realtime-20261129"' if "gemini-bycost" not in pools[0] else pools[0])
    (out / f"w34-{level}-realtime.toml").write_text(text)
print(sorted(p.name for p in out.glob("*.toml")))
