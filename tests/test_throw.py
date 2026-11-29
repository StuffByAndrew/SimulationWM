import numpy as np

from sim2sim import throw

TABLE = {"balls": ["a", "b", "c"], "ball_radius_m": .02, "inner_half_width_m": .1, "floor_top_m": .012, "rim_m": .132,
         "table": {"x": [-.38, .38], "y": [-.42, .26], "top": .4}}
ADDRESSES = [(0, 0), (7, 6), (14, 12)]  # three free joints
BASKET = (0., .65, -.3)
ON_TABLE, IN_BASKET, FLOOR, HELD = (0., -.2, .42), (.03, .62, -.268), (.6, .2, -.28), (0., -.1, 1.)


def state(*positions, speed=0.):
    qpos, qvel = np.zeros(21), np.zeros(18)
    for (q, d), p in zip(ADDRESSES, positions):
        qpos[q:q + 3], qpos[q + 3] = p, 1.
        qvel[d] = speed
    return qpos, qvel


def test_status_categories():
    assert throw.status(*state(ON_TABLE, IN_BASKET, FLOOR), ADDRESSES, TABLE, BASKET) == ["table", "basket", "lost"]
    assert throw.status(*state(HELD, IN_BASKET, IN_BASKET, speed=1.), ADDRESSES, TABLE, BASKET) == ["other", "lost", "lost"]
    beside = (IN_BASKET[0] + .11, *IN_BASKET[1:])  # outside the interior: on the floor next to the basket
    assert throw.status(*state(beside, ON_TABLE, ON_TABLE), ADDRESSES, TABLE, BASKET) == ["lost", "table", "table"]


def test_outcome_counts_and_throw_order():
    none = [(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (5., *state(ON_TABLE, ON_TABLE, ON_TABLE))]
    result = throw.outcome(none, ADDRESSES, TABLE, BASKET)
    assert result["in_basket"] == 0 and result["throws_attempted"] == 0 and result["first_throw_success"] is None
    states = [(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (10., *state(ON_TABLE, HELD, FLOOR)), (30., *state(IN_BASKET, HELD, FLOOR)),
              (40., *state(IN_BASKET, IN_BASKET, FLOOR))]
    result = throw.outcome(states, ADDRESSES, TABLE, BASKET)
    assert result["in_basket"] == 2 and abs(result["success_rate"] - 2 / 3) < 1e-12
    assert [(t["ball"], t["time_s"], t["outcome"]) for t in result["throws"]] == [("c", 10., "lost"), ("a", 30., "basket"), ("b", 40., "basket")]
    assert result["first_throw_success"] is False and abs(result["time_per_throw_s"] - 40 / 3) < 1e-12
    full = throw.outcome([(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (9., *state(IN_BASKET, IN_BASKET, IN_BASKET))], ADDRESSES, TABLE, BASKET)
    assert full["in_basket"] == 3 and full["success_rate"] == 1 and full["first_throw_success"] is True
