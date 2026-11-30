"""Wave 41 (2026-11-30): the world-model protocol (sandbox_agent.py --jepa, after joint-embedding predictive architectures) with the
world model as the agent's code (jepa-code) or its MuJoCo project (jepa-mjcf), against the plain harness (control), on four levels.
Each level's arms differ only in the agent command (and the run name); all are 4 h wall, Neon, BYCOST. tunnel-nonlinear is the
latch-out config with only the scene swapped to tunnel_nonlinear (the stick starts in the bore; same sensing as latch-out).
Run: python experiments/configs/generate-jepa.py  (writes wave41-20261130/*.toml)."""
from pathlib import Path
import re

HERE = Path(__file__).parent
OUT = HERE / "wave41-20261130"
BASE = '["/usr/local/bin/python", "/opt/agent/sandbox_agent.py"'
ARMS = {"control": "", "jepa-code": ', "--jepa", "code"', "jepa-mjcf": ', "--jepa", "mjcf"'}
LEVELS = {"tetra-spring-block": "bycost-20261127/w29-tetra-spring-block-neon.toml",
          "marble-heavy-hint": "wave33-20261128/batch-b/w33-marble-heavy-hint-control.toml",
          "latch-out": "wave33-20261128/batch-a/w33-latch-out-control.toml",
          "tunnel-nonlinear": "wave33-20261128/batch-a/w33-latch-out-control.toml"}
SETTINGS = {"wall_seconds": "14400", "provider_hold_seconds": "129600", "api_key_env": '"GEMINI_API_KEY_BYCOST"', "max_cost_usd": "1000.0",
            "cost_pool": '"gemini-bycost"', "cost_pool_usd": "15000.0"}


def setting(text, key, value):
    text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
    assert n == 1, key
    return text


def nonlinear(text):
    """The latch-out config with the scene swapped to tunnel_nonlinear (every occurrence of the environment name and its factor)."""
    assert text.count("tunnel_latch_out") == 4, text.count("tunnel_latch_out")  # environment, scene description, source, source_dir
    text = text.replace("tunnel_latch_out", "tunnel_nonlinear")
    return text.replace("stick starts outside the bore", "stick starts in the bore")


OUT.mkdir(exist_ok=True)
for level, source in LEVELS.items():
    text = (HERE / source).read_text()
    text = nonlinear(text) if level == "tunnel-nonlinear" else text
    assert text.count(BASE + "]") == 1, "the baseline runs the plain harness"
    text = re.sub(r"^checkpoint_wall_seconds = .*\n", "", text, flags=re.M)  # the 4 h wall replaces any 4 h checkpoint hold
    for key, value in SETTINGS.items():
        text = setting(text, key, value)
    for arm, flags in ARMS.items():
        variant = setting(text.replace(BASE + "]", BASE + flags + "]"), "name", '"Wave 41 · %s · world-model protocol: %s"' % (level, arm))
        variant = re.sub(r'^factor = "(.*)"$', lambda m: 'factor = "%s; world-model protocol: %s"' % (m.group(1).split("; harness aid")[0], arm),
                         variant, count=1, flags=re.M)
        (OUT / f"w41-{level}-{arm}.toml").write_text(variant)
print("wrote", len(list(OUT.glob("*.toml"))), "configs under", OUT)
