"""Write the basket-throw levels environments/panda_small/throw_basket/ (2026-11-29, wave 35) and throw_basket_small/ (wave 36:
the same scene with only a smaller basket inside; LEVELS): the Franka (unchanged shared fixture) on
the panda_small table with ten light rubber balls in reach, and a static basket that only the task phase places (the private
[task_phase] placement) beyond the table, out of the arm's reach but within a throw. During the explore phase the basket is
parked far below the floor: beyond the far clip plane of every permitted camera pose, unreachable and without contacts.
The floor is lowered so that a ball that leaves the table is out of the arm's reach. Pure text generation, no MuJoCo:
python experiments/validation/throw-scenes.py"""
from pathlib import Path
import numpy as np

TOP, TABLE = .40, (-.38, .38, -.42, .26)  # table top z and x/y extent, as in panda_small
BASE = np.array([0., -.65])               # Franka base axis (robot/panda.xml link0)
GROUND = -.30                    # m floor height: a ball on the floor is >= 1.0 m below the shoulder, beyond the arm's ~0.95 m reach
BALL_R, BALL_MASS = .02, .020    # m, kg: 40 mm rubber ball of 20 g (fits the 80 mm jaws; the ~1 N per finger pinch holds it at ~100 m/s^2)
# Grippy rubber (sliding 1.2, condim 6) with rolling resistance 0.8 mm so a nudged ball stops within centimetres on the table.
BALL_FRICTION = "1.2 .005 .0008"
ROWS, COLUMNS = (-.25, -.14), (-.24, -.12, 0., .12, .24)  # ball grid on the table, 0.40-0.62 m from the base axis
BALL_RGBA = [(.90, .20, .15), (.95, .55, .10), (.92, .85, .15), (.45, .80, .20), (.10, .60, .35),
             (.15, .70, .85), (.20, .35, .90), (.55, .30, .85), (.90, .40, .75), (.95, .95, .95)]
# Basket: an open square box standing on the floor, 120 mm deep, on a 40 mm solid base. Ball and basket contacts are stiff
# (solref .004 1, the stiffest stable value at the 2 ms step, as the sealed boxes): a ball landing at ~5 m/s penetrates ~2 cm,
# which the softer default (.02) would push through the base. Damping ratio 1 (no bounce) and the padded inside's rolling
# resistance (20 mm, about 10 m/s^2 of deceleration for the ball) stop a ball that drops in within a few tenths of a second
# instead of letting it roll between the walls.
BASKET_DEPTH, BASKET_WALL, BASKET_FLOOR = .12, .015, .04
# Level -> basket inner half-width (m). throw_basket: 200 mm square inside (wave 35; the landing centre may be 80 mm off the
# axis). throw_basket_small: 113.7 mm (non-round), 36.85 mm usable landing half-width, so a throw must be about twice as
# accurate (wave 36); everything else, including the [task_phase] list, is identical.
LEVELS = {"throw_basket": .10, "throw_basket_small": .05685}
BASKET_FRICTION, SOLREF = "1 .02 .02", ".004 1"
BASKET_RGBA, RIM_RGBA = ".12 .16 .40 1", ".95 .95 .95 1"
# Task-phase basket positions (floor-centre x, y): distance from the base axis and azimuth (positive toward -x, i.e. the
# Franka's joint-1 angle that faces it). Every one is beyond the table and the arm's reach; experiments/validation/throw-check.py
# lands a scripted throw in each.
BASKETS = ((1.30, 0.), (1.45, 20.), (1.20, -32.), (1.60, -12.))
PARKED = (0., 0., -60.)          # explore-phase basket pose: 60 m below the floor
# Fixed model statistics (the parked basket must not inflate them): far clip ZFAR x EXTENT = 15 m, so a camera within the
# permitted +-4 m box (at most 6.9 m from the origin) never sees the parked basket 60 m down.
CENTER, EXTENT, ZNEAR, ZFAR = (0., 0., .3), 1.5, .01, 10.
# Fixed camera: front-right, beyond the basket field and looking back at the Franka, so the table never hides a basket; it
# frames the table, every basket placement, the pedestal and the throwing arm (throw-check.py).
EYE, TARGET, FOVY = np.array([2.0, 1.4, 1.4]), np.array([0., .15, .2]), 55
# Reference open-loop throw (public arm_target actions; throw-check.py): pick a ball fingertips down, carry it to WINDUP and
# swing in the vertical plane at joint 1 = basket azimuth (q3 = q5 = 0) to FOLLOW over T ticks with the gripper closed;
# open it fully over OPEN_TICKS from release tick k and finish the swing open. Q7 turns the jaws across the swing plane.
Q7, WINDUP, FOLLOW, OPEN_TICKS = .785, (-.2, -2.6, 2.), (.2, -.6, 1.2), 4  # (q2, q4, q6)
# Per basket placement (BASKETS order): T, whose held-ball ballistic landing distance peaks at the basket, and k near that
# peak, where the landing is least sensitive to the release time (experiments/validation/throw-explore.py).
THROWS = ((140, 72), (120, 66), (160, 79), (105, 60))
# Private arm probes for the `dynamics` metric: the reference throw of one ball toward a basket placement (with no basket in
# the evaluated scenes), then FLIGHT_TICKS of flight. PICKS: pre-grasp, grasp and lift joint targets from the public
# planner's IK, exactly as throw-check.py computes them.
ARM_PROBES, FLIGHT_TICKS = (("throw_straight", "ball2", 0), ("throw_angled", "ball7", 2)), 750
PICKS = {"ball2": ([-0.130122, -0.064041, 0.13363, -2.727728, 0.018615, 2.664192, 0.772095],
                   [-0.096545, 0.334257, 0.061322, -2.67871, -0.154816, 3.010837, 0.900305],
                   [-0.197026, -0.381057, 0.196802, -2.622843, 0.093322, 2.246341, 0.712923]),
         "ball7": ([-0.004018, 0.197325, 0.003917, -2.365358, -0.001403, 2.562681, 0.786395],
                   [-0.003096, 0.492294, 0.002545, -2.326918, -0.003796, 2.819217, 0.788145],
                   [-0.005192, -0.043057, 0.005162, -2.278369, 0.000282, 2.235316, 0.78519])}


def fmt(v):
    return " ".join(f"{float(x):.6f}" for x in v)


def xyaxes(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(forward, [0, 0, 1]); x /= np.linalg.norm(x)
    return fmt([*x, *np.cross(x, forward)])


def basket_position(distance, azimuth_deg):
    a = np.radians(azimuth_deg)
    return [float(BASE[0] - distance * np.sin(a)), float(BASE[1] + distance * np.cos(a)), GROUND]


def throw_pose(azimuth_deg, q246):
    return [float(np.radians(azimuth_deg)), q246[0], 0., q246[1], 0., q246[2], Q7]


def pick_steps(pre, grip, lift):
    """(joint targets, gripper width, ticks) arm_target steps: open above the ball, descend, close, lift."""
    return ((pre, .08, 600), (grip, .08, 400), (grip, 0., 300), (lift, 0., 500))


def carry_steps(windup):
    return ((windup, 0., 1000), (windup, 0., 200))


def swing_steps(azimuth_deg, ticks, release):
    """The swing as three arm_target steps along one linear target ramp: closed to tick k, opening, open to the end."""
    a, b = np.array(throw_pose(azimuth_deg, WINDUP)), np.array(throw_pose(azimuth_deg, FOLLOW))
    at = lambda k: (a + (b - a) * k / ticks).tolist()  # noqa: E731
    return ((at(release), 0., release), (at(release + OPEN_TICKS), .08, OPEN_TICKS), (b.tolist(), .08, ticks - release - OPEN_TICKS))


def probe_steps(ball, placement):
    azimuth, (ticks, release) = BASKETS[placement][1], THROWS[placement]
    steps = [*pick_steps(*PICKS[ball]), *carry_steps(throw_pose(azimuth, WINDUP)), *swing_steps(azimuth, ticks, release)]
    return steps + [(steps[-1][0], .08, FLIGHT_TICKS)]


BALLS = [(f"ball{k}", (x, y, TOP + BALL_R)) for k, (y, x) in enumerate(((y, x) for y in ROWS for x in COLUMNS))]
POSITIONS = [basket_position(*b) for b in BASKETS]
RIM = BASKET_FLOOR + BASKET_DEPTH  # rim height above the basket's floor-level origin
for (x, y, _), inner in ((p, i) for p in POSITIONS for i in LEVELS.values()):  # the whole basket is off the table footprint
    assert x - inner - BASKET_WALL > TABLE[1] or x + inner + BASKET_WALL < TABLE[0] or y - inner - BASKET_WALL > TABLE[3], (x, y)


def scene(level):
    BASKET_IN = LEVELS[level]
    balls = "\n".join(f'''    <body name="{name}" pos="{fmt(pos)}">
      <freejoint name="{name}_free"/>
      <geom name="{name}_geom" type="sphere" size="{BALL_R:g}" mass="{BALL_MASS:g}" friction="{BALL_FRICTION}" condim="6" solref="{SOLREF}" rgba="{fmt(rgba)} 1"/>
    </body>''' for (name, pos), rgba in zip(BALLS, BALL_RGBA))
    h, t = BASKET_IN + BASKET_WALL, BASKET_WALL / 2
    walls = [("xlo", (-BASKET_IN - t, 0), (t, h)), ("xhi", (BASKET_IN + t, 0), (t, h)),
             ("ylo", (0, -BASKET_IN - t), (BASKET_IN, t)), ("yhi", (0, BASKET_IN + t), (BASKET_IN, t))]
    basket = "\n".join(f'      <geom name="basket_wall_{side}" type="box" pos="{x:g} {y:g} {BASKET_FLOOR + BASKET_DEPTH / 2:g}" '
                       f'size="{sx:g} {sy:g} {BASKET_DEPTH / 2:g}" friction="{BASKET_FRICTION}" solref="{SOLREF}" rgba="{BASKET_RGBA}"/>' for side, (x, y), (sx, sy) in walls)
    rims = "\n".join(f'      <geom name="basket_rim_{side}" type="box" pos="{x:g} {y:g} {RIM + .002:g}" size="{sx:g} {sy:g} .002" '
                     f'contype="0" conaffinity="0" rgba="{RIM_RGBA}"/>' for side, (x, y), (sx, sy) in walls)
    return f'''<mujoco model="panda_small_{level}">
  <!-- Researcher-only. Basket-throw level: ten {2000 * BALL_R:g} mm rubber balls of {1000 * BALL_MASS:g} g on the table; a static basket
       ({2000 * BASKET_IN:g} mm square inside, {1000 * BASKET_DEPTH:g} mm deep) parked {-PARKED[2]:g} m below the floor until the task phase
       places it beyond the table (manifest [task_phase]). Explicit statistics keep the parked basket from changing the
       camera clip planes. Elliptic cones with impratio 10 for the weak fixture grip, as the sealed boxes. -->
  <compiler angle="radian" autolimits="true" meshdir="../robot/assets"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <statistic center="{fmt(CENTER)}" extent="{EXTENT:g}"/>
  <visual><map znear="{ZNEAR:g}" zfar="{ZFAR:g}"/></visual>
  <default><geom friction=".8 .01 .001"/></default>
  <worldbody>
    <light name="key" directional="true" pos="-2 -3 4" dir="1 1 -2" diffuse=".85 .82 .76"/>
    <light name="fill" directional="true" pos="2 1 3" dir="-1 -1 -2" diffuse=".3 .36 .45" castshadow="false"/>
    <camera name="fixed" pos="{fmt(EYE)}" xyaxes="{xyaxes(EYE, TARGET)}" fovy="{FOVY}"/>
    <geom name="ground" type="plane" pos="0 0 {GROUND:g}" size="8 8 .1" rgba=".55 .57 .58 1"/>
    <geom name="table" type="box" pos="{(TABLE[0] + TABLE[1]) / 2:g} {(TABLE[2] + TABLE[3]) / 2:g} {TOP - .05:g}" size="{(TABLE[1] - TABLE[0]) / 2:g} {(TABLE[3] - TABLE[2]) / 2:g} .05" rgba=".65 .52 .37 1"/>
    <geom name="panda_pedestal" type="box" pos="0 -.65 {(TOP + GROUND) / 2:g}" size=".13 .13 {(TOP - GROUND) / 2:g}" rgba=".25 .28 .32 1"/>
{balls}
    <body name="basket" pos="{fmt(PARKED)}">
      <geom name="basket_floor" type="box" pos="0 0 {BASKET_FLOOR / 2:g}" size="{h:g} {h:g} {BASKET_FLOOR / 2:g}" friction="{BASKET_FRICTION}" solref="{SOLREF}" rgba="{BASKET_RGBA}"/>
{basket}
{rims}
    </body>
  </worldbody>
  <include file="../robot/panda.xml"/>
</mujoco>
'''


def manifest(level):
    names = [name for name, _ in BALLS]
    quoted = ", ".join(f'"{n}"' for n in names)
    return f'''name = "panda_small_{level}"
scene = "scene.xml"
camera = "fixed"
graspable_bodies = [{quoted}]
object_bodies = [{quoted}]
object_geoms = [{", ".join(f'"{n}_geom"' for n in names)}]

[correspondence]
{chr(10).join(f'{n} = "{n}"' for n in names)}

# Private task-phase placement (generated by experiments/validation/throw-scenes.py): at the start of the task phase the
# controller resets the reference world and moves the static basket from its parked pose to one of these floor positions,
# chosen by the run's private seed. Each is beyond the table and the arm's reach; throw-check.py lands a scripted throw in each.
[task_phase]
place = [{{ body = "basket", positions = [{", ".join("[" + ", ".join(f"{v:.6f}" for v in p) + "]" for p in POSITIONS)}] }}]

# Private outcome geometry for src/sim2sim/throw.py (success = balls resting inside the basket at the end of the task phase).
[throw]
balls = [{quoted}]
basket = "basket"
ball_radius_m = {BALL_R}
inner_half_width_m = {LEVELS[level]}
floor_top_m = {BASKET_FLOOR}
rim_m = {RIM}
table = {{ x = [{TABLE[0]}, {TABLE[1]}], y = [{TABLE[2]}, {TABLE[3]}], top = {TOP} }}

# Private arm probes (dynamics metric): the reference throw of one ball, then its flight (no basket in the evaluated scenes).
{chr(10).join(probe(*p) for p in ARM_PROBES)}'''


def probe(name, ball, placement):
    steps = "".join(f'''[[arm_probes.steps]]
joint_targets = [{", ".join(f"{v:.6f}" for v in q)}]
gripper_width_m = {width:g}
ticks = {ticks}
''' for q, width, ticks in probe_steps(ball, placement))
    return f'''
[[arm_probes]]
name = "{name}"
target_body = "{ball}"
{steps}'''


def outputs():
    return {Path("environments/panda_small") / level / name: (scene if name == "scene.xml" else manifest)(level)
            for level in LEVELS for name in ("scene.xml", "manifest.toml")}


if __name__ == "__main__":
    for (d, a), p in zip(BASKETS, POSITIONS):
        print(f"basket {d:.2f} m at {a:+.0f} deg -> floor centre ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")
    for target, text in outputs().items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print("wrote", target)
