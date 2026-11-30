"""Wave 38 (2026-11-30): context management, the default summary compaction vs Context-Language-Model self-editing (sandbox_agent.py
--context clm, Shao et al. 2026), on an easy, a medium and a hard level. Each pair is its wave-33 control config with only the agent
command (and the run name) changed; both arms use the same 100K-token budget (summary threshold = CLM budget), 4 h wall, Neon, BYCOST.
Run: python experiments/configs/generate-clm-context.py  (writes wave38-20261130/*.toml)."""
from pathlib import Path
import re

HERE = Path(__file__).parent
OUT = HERE / "wave38-20261130"
BASE = '["/usr/local/bin/python", "/opt/agent/sandbox_agent.py"'
ARMS = {"summary": "", "clm": ', "--context", "clm"'}
LEVELS = {"tetra-spring-k": ("easy", "wave33-20261128/batch-b/w33-tetra-spring-k-control.toml"),
          "marble-heavy-hint": ("medium", "wave33-20261128/batch-b/w33-marble-heavy-hint-control.toml"),
          "latch-out": ("hard", "wave33-20261128/batch-a/w33-latch-out-control.toml")}
BYCOST = {"api_key_env": '"GEMINI_API_KEY_BYCOST"', "max_cost_usd": "1000.0", "cost_pool": '"gemini-bycost"', "cost_pool_usd": "15000.0"}


def setting(text, key, value):
    text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
    assert n == 1, key
    return text


OUT.mkdir(exist_ok=True)
for level, (difficulty, source) in LEVELS.items():
    text = (HERE / source).read_text()
    assert text.count(BASE + "]") == 1, "the wave-33 control runs the plain harness"
    for key, value in BYCOST.items():
        text = setting(text, key, value)
    for arm, flags in ARMS.items():
        variant = text.replace(BASE + "]", BASE + flags + "]")
        variant = setting(variant, "name", '"Wave 38 · %s (%s) · context: %s"' % (level, difficulty, arm))
        variant = re.sub(r'^factor = "(.*)"$', lambda m: 'factor = "%s; context management: %s"' % (m.group(1).split("; harness aid")[0], arm),
                         variant, count=1, flags=re.M)
        (OUT / f"w38-{level}-{arm}.toml").write_text(variant)
print("wrote", len(list(OUT.glob("*.toml"))), "configs under", OUT)
