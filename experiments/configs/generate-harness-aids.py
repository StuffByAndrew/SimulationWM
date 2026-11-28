"""Wave 33 (harness aids, 2026-11-28): one harness component per arm against a control, on 8 levels in two batches.

Every arm of a level is its baseline Neon config with only the agent command changed (one sandbox_agent.py switch, or the
short-context compaction flags); all arms and the control share a 4 h wall, the same key, image, task and observations.
Run: python experiments/configs/generate-harness-aids.py  (writes wave33-20261128/batch-{a,b}/*.toml)."""
from pathlib import Path
import re

HERE = Path(__file__).parent
OUT = HERE / "wave33-20261128"
BASE = '["/usr/local/bin/python", "/opt/agent/sandbox_agent.py"'
ARMS = {"control": "", "replay": ', "--replay"', "ledger": ', "--ledger"', "skeptic": ', "--skeptic"', "coverage": ', "--coverage"',
        "shortctx": ', "--compact-tokens", "50000", "--keep-turns", "2"'}
# batch: [(short level name, baseline config, key)]; within a level every arm uses the same key.
BATCHES = {"a": [("latch-out", "gemini-20261120/w20-latch-out-neon.toml", "main"),
                 ("hand-smooth-mesh", "gemini-20261120/w21-hand-smooth-mesh-neon.toml", "main"),
                 ("cloth-holes", "gemini-20261120/w22-cloth-holes-neon.toml", "bycost"),
                 ("cube-spring-block-mjcf", "wave26-20261124/w26-cube-spring-block-mjcf.toml", "bycost")],
           "b": [("marble-heavy-hint", "gemini-20261120/w19-marble-heavy-hint-neon.toml", "main"),
                 ("tetra-spring-k", "gemini-20261120/w11-tetra-spring-k-neon.toml", "main"),
                 ("bottle-contents-1grasp", "wave32-20261125/w32-bottle-contents-1grasp.toml", "bycost"),
                 ("hand-spiky", "wave25-20261123/w25-hand-spiky-control.toml", "bycost")]}
KEYS = {"main": {"api_key_env": '"GEMINI_API_KEY"', "max_cost_usd": "1000000.0", "cost_pool": '"harness-aids-20261128"', "cost_pool_usd": "1000000.0"},
        "bycost": {"api_key_env": '"GEMINI_API_KEY_BYCOST"', "max_cost_usd": "1000.0", "cost_pool": '"gemini-bycost"', "cost_pool_usd": "15000.0"}}


def setting(text, key, value):
    text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
    assert n == 1, key
    return text


def variant(text, level, arm, key):
    command = BASE + ARMS[arm] + "]"
    assert text.count(BASE + "]") == 1, "baseline must run the plain harness"
    text = text.replace(BASE + "]", command)
    text = re.sub(r"^checkpoint_wall_seconds = .*\n", "", text, flags=re.M)  # the 4 h wall replaces the 4 h checkpoint hold
    for name, value in (("wall_seconds", "14400"), ("provider_hold_seconds", "129600"), *KEYS[key].items()):
        text = setting(text, name, value)
    label = "harness aid: " + (arm if arm != "control" else "none (control)")
    text = re.sub(r'^name = "(.*)"$', lambda m: 'name = "Wave 33 · %s · %s · %s"' % (level, label, m.group(1)), text, count=1, flags=re.M)
    text = re.sub(r'^factor = "(.*)"$', lambda m: 'factor = "%s; %s"' % (m.group(1), label), text, count=1, flags=re.M)
    return text


for batch, levels in BATCHES.items():
    folder = OUT / ("batch-" + batch)
    folder.mkdir(parents=True, exist_ok=True)
    for level, source, key in levels:
        text = (HERE / source).read_text()
        for arm in ARMS:
            (folder / f"w33-{level}-{arm}.toml").write_text(variant(text, level, arm, key))
print("wrote", sum(1 for _ in OUT.rglob("*.toml")), "configs under", OUT)
