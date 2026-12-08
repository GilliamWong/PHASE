"""Checks PHASE's labeling rule, its potential and shaping, and how the agent
uses them."""

import math

import numpy as np
import pytest
import torch

from rlpd.agent import AgentConfig, RLPDAgent, capture_cuda_graph
from rlpd.data import TransitionBuffer, sample_mixed
from rlpd.phase import FeatureSet, Phase, PhaseConfig, can_features, lift_features, square_features

OBS_DIM = 19  # Lift's flattened observation
SMALL = AgentConfig(hidden_dims=(32, 32), num_qs=4, num_min_qs=2)


def _lift_observations(cube_from_eef_x):
    """Lift observations that differ only in the cube-from-end-effector x."""
    observations = np.zeros((len(cube_from_eef_x), OBS_DIM), np.float32)
    observations[:, 7] = cube_from_eef_x
    return observations


def _phase(device=torch.device("cpu"), epsilon_multiple=2.0, shaping_scale=1.0, kernel_width_multiple=1.0, **rule):
    # Demo states at x = 0, 0.1, ..., 1.0: nearest-neighbor spacing 0.1 in x,
    # so epsilon is 0.2 in x. The other features are constant (std floored).
    demos = torch.as_tensor(_lift_observations(np.linspace(0.0, 1.0, 11)), device=device)
    config = PhaseConfig(
        phase=True,
        epsilon_multiple=epsilon_multiple,
        shaping_scale=shaping_scale,
        kernel_width_multiple=kernel_width_multiple,
        **rule,
    )
    return Phase(config, "lift", demos, capacity=100, discount=0.9)


def test_cross_demo_epsilon_uses_the_gap_between_demos():
    # Catches the cross-demo reference counting neighbors within the same
    # demo, which would make it the step spacing again.
    xs = np.concatenate([np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 11) + 0.04])
    demos = torch.as_tensor(_lift_observations(xs))
    ids = torch.tensor([0] * 11 + [1] * 11)
    config = PhaseConfig(phase=True, epsilon_multiple=1.5, epsilon_reference="cross_demo")
    phase = Phase(config, "lift", demos, capacity=10, discount=0.9, demo_ids=ids)
    x_std = float(phase.feature_std[0])
    # Within a demo, states are 0.1 apart; the other demo runs 0.04 away.
    np.testing.assert_allclose(phase.cross_demo_spacing * x_std, 0.04, rtol=1e-4)
    np.testing.assert_allclose(phase.epsilon * x_std, 0.06, rtol=1e-4)
    same_demo = torch.as_tensor(_lift_observations(np.linspace(0.0, 1.0, 11)))
    with pytest.raises(ValueError, match="demo_ids"):
        Phase(config, "lift", same_demo, capacity=10, discount=0.9)


def test_lift_features_read_the_documented_observation_slots():
    # Catches feature slices pointing at the wrong observation entries
    # (e.g. the absolute end-effector position instead of the relative one).
    observation = np.arange(OBS_DIM, dtype=np.float32)
    features = lift_features(torch.as_tensor(observation)).numpy()
    np.testing.assert_array_equal(features, [7, 8, 9, 17 - 18, 2])


def test_can_features_read_the_documented_observation_slots():
    # Catches slices into Can's 23-dim observation (object-state 0:14,
    # end-effector position 14:17, quaternion 17:21, fingers 21:23) that point
    # at the wrong entries, e.g. the gripper-frame relative position at 0:3.
    observation = np.arange(23, dtype=np.float32)
    features = can_features(torch.as_tensor(observation)).numpy()
    np.testing.assert_array_equal(features, [7 - 14, 8 - 15, 9 - 16, 21 - 22, 7, 8, 9])


def test_square_features_read_positions_and_the_nut_yaw():
    # Catches the wrong observation slots, a quaternion read in w x y z order
    # (robosuite's is x y z w), or a yaw that does not treat 90-degree turns
    # of the square nut alike.
    observation = np.zeros(23, dtype=np.float32)
    observation[7:10] = [0.1, 0.2, 0.9]  # nut position
    observation[14:17] = [0.0, 0.5, 1.0]  # end effector
    observation[21:23] = [0.03, -0.02]  # fingers
    for yaw in (0.3, 0.3 + np.pi / 2, 0.3 - np.pi):
        observation[10:14] = [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]
        features = square_features(torch.as_tensor(observation)).numpy()
        np.testing.assert_allclose(features[:7], [0.1, -0.3, -0.1, 0.05, 0.1, 0.2, 0.9], atol=1e-6)
        np.testing.assert_allclose(features[7:], [np.cos(1.2), np.sin(1.2)], atol=1e-5)


def test_epsilon_is_a_multiple_of_the_demo_spacing_in_normalized_units():
    phase = _phase(epsilon_multiple=3.0)
    x_std = np.std(np.linspace(0.0, 1.0, 11), ddof=1)  # torch.std is unbiased
    np.testing.assert_allclose(phase.demo_spacing, 0.1 / x_std, rtol=1e-5)
    np.testing.assert_allclose(phase.epsilon, 0.3 / x_std, rtol=1e-5)


# Demo states cover x in [0, 1] and epsilon is 0.2, so x is near D_good
# within (-0.2, 1.2). FR is label_rule="first_return", PS "per_state".
FR, PS = {}, {"label_rule": "per_state"}
SHAPE_ON_ROUTE = {"on_route_shape_only": True}


@pytest.mark.parametrize(
    "rule, xs, case, bc, centers",
    [
        # Takeover near D_good: clone everything, shape nothing.
        (FR, [0.55, 3.0, 0.5], "on_route", [1, 1], []),
        # First return at tau* = 2 (x = 0.95): clone a_0, a_1; shape s_2..s_K,
        # including the later excursion to x = 2.
        (FR, [5.0, 3.0, 0.95, 2.0, 0.5], "split", [1, 1, 0, 0], [0.95, 2.0, 0.5]),
        # Only the handback state returns: tau* = K, one center.
        (FR, [5.0, 3.0, 0.3], "split", [1, 1], [0.3]),
        # Never returns: clone everything, shape nothing.
        (FR, [5.0, 3.0, 4.0], "no_return", [1, 1], []),
        # Per state: clone actions taken far away (including at x = 2 after
        # the return); shape only near states, never the takeover state.
        (PS, [5.0, 3.0, 0.95, 2.0, 0.5], "split", [1, 1, 0, 1], [0.95, 0.5]),
        (PS, [0.55, 3.0, 0.5], "on_route", [0, 1], [0.5]),
        # On-route interventions shaped instead of cloned; splits unchanged.
        (SHAPE_ON_ROUTE, [0.55, 3.0, 0.5], "on_route", [0, 0], [3.0, 0.5]),
        (SHAPE_ON_ROUTE, [5.0, 3.0, 0.95, 2.0, 0.5], "split", [1, 1, 0, 0], [0.95, 2.0, 0.5]),
        # Hysteresis 2: one-state touches of D_good do not count as a return...
        ({"hysteresis_steps": 2}, [5.0, 3.0, 0.95, 2.0, 0.5], "no_return", [1, 1, 1, 1], []),
        # ...a two-state return does, and a one-state excursion after it stays near.
        ({"hysteresis_steps": 2}, [5.0, 3.0, 0.95, 0.9, 2.0, 0.5], "split", [1, 1, 0, 0, 0], [0.95, 0.9, 2.0, 0.5]),
        ({**PS, "hysteresis_steps": 2}, [5.0, 3.0, 0.95, 0.9, 2.0, 0.5], "split", [1, 1, 0, 0, 0], [0.95, 0.9, 2.0, 0.5]),
        # Shape-all: every state after the takeover is a center; BC labels unchanged.
        ({"shape_all_interventions": True}, [5.0, 3.0, 0.95, 2.0, 0.5], "split", [1, 1, 0, 0], [3.0, 0.95, 2.0, 0.5]),
        ({"shape_all_interventions": True}, [5.0, 3.0, 4.0], "no_return", [1, 1], [3.0, 4.0]),
        ({**PS, "shape_all_interventions": True}, [0.55, 3.0, 0.5], "on_route", [0, 1], [3.0, 0.5]),
    ],
)
def test_labeling_rules(rule, xs, case, bc, centers):
    # Catches an off-by-one in the switch, the takeover state becoming a
    # shaping center, BC-all cases adding shaping support, or a rule option
    # cloning or shaping the wrong states.
    phase = _phase(**rule)
    label = phase.label(_lift_observations(xs))
    assert label.case == case
    np.testing.assert_array_equal(label.bc, np.array(bc, bool))
    support = phase.support.points[: len(phase.support), 0] * phase.feature_std[0] + phase.feature_mean[0]
    np.testing.assert_allclose(support.numpy(), centers, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(xs)[label.centers], centers, rtol=1e-5)


RF = {"label_rule": "recover_and_finish"}


@pytest.mark.parametrize(
    "rule, succeeded, bc",
    [
        # Handed back (or failed): as first_return, the recovery only.
        ({**RF, "finish_steps": 2}, False, [1, 1, 0, 0, 0, 0]),
        # Completing the task: the recovery and the last two actions, not the middle...
        ({**RF, "finish_steps": 2}, True, [1, 1, 0, 0, 1, 1]),
        # ...or the whole takeover, with 0 or more steps than it has.
        (RF, True, [1, 1, 1, 1, 1, 1]),
        ({**RF, "finish_steps": 50}, True, [1, 1, 1, 1, 1, 1]),
        # The other rules do not look at how the takeover ended.
        (FR, True, [1, 1, 0, 0, 0, 0]),
    ],
)
def test_recover_and_finish_adds_the_end_of_takeovers_that_complete_the_task(rule, succeeded, bc):
    # Catches the finish cloned for takeovers that did not succeed, the wrong
    # end of the takeover cloned, or the middle cloned as well.
    label = _phase(**rule).label(_lift_observations([5.0, 3.0, 0.95, 0.9, 0.8, 0.7, 0.5]), succeeded=succeeded)
    np.testing.assert_array_equal(label.bc, np.array(bc, bool))


def test_scattered_finish_clones_as_many_actions_as_the_end_would_but_elsewhere():
    # Catches the control cloning a different amount than the rule it is a
    # control for, touching takeovers that did not succeed, or always
    # picking the end after all.
    demos = torch.as_tensor(_lift_observations(np.linspace(0.0, 1.0, 11)))
    config = PhaseConfig(phase=True, label_rule="recover_and_finish", finish_steps=2, finish_placement="scattered")
    phase = Phase(config, "lift", demos, capacity=1000, discount=0.9, rng=np.random.default_rng(0))
    xs = [5.0, 3.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]  # recovery: the first two of eight actions
    labels = np.array([phase.label(_lift_observations(xs), succeeded=True).bc for _ in range(30)])
    assert (labels.sum(axis=1) == 4).all() and labels[:, :2].all()
    assert labels[:, 2:6].any() and not labels[:, 6:].all()
    np.testing.assert_array_equal(phase.label(_lift_observations(xs)).bc, [1, 1, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        _phase(label_rule="recover_and_finish", finish_placement="scattered", finish_steps=2)  # no rng


@pytest.mark.parametrize(
    "xs",
    [[0.55, 3.0, 0.5], [5.0, 3.0, 0.95, 2.0, 0.5], [5.0, 3.0, 4.0]],
)
def test_all_rule_clones_and_shapes_everything_regardless_of_d_good(xs):
    # Catches the BC-all + shape-all control consulting D_good, or making
    # the takeover state a center.
    phase = _phase(label_rule="all")
    label = phase.label(_lift_observations(xs))
    assert label.bc.all() and len(label.bc) == len(xs) - 1
    np.testing.assert_allclose(np.asarray(xs)[label.centers], xs[1:])


@pytest.mark.parametrize("rule, expected", [("all", [False, True, False, True]),
                                            ("first_return", [False, True, False, False])])
def test_oracle_mask_only_removes_bc_labels(rule, expected):
    # Catches the oracle controls cloning an action the rule did not label
    # (first_return clones only the two actions before the return to D_good),
    # leaving a masked action cloned, changing the shaping centers, or a
    # misaligned mask being accepted.
    xs = [5.0, 3.0, 0.95, 2.0, 0.5]
    mask = np.array([False, True, False, True])
    masked, plain = _phase(label_rule=rule), _phase(label_rule=rule)
    label, unmasked = masked.label(_lift_observations(xs), mask), plain.label(_lift_observations(xs))
    assert label.bc.tolist() == expected
    np.testing.assert_array_equal(label.centers, unmasked.centers)
    assert label.case == unmasked.case
    with pytest.raises(ValueError, match="cloneable"):
        masked.label(_lift_observations(xs), mask[:3])


def test_random_rule_matches_its_bc_fraction_and_shapes_the_rest():
    # Catches the matched-amount control cloning the wrong share, or shaping
    # states whose actions it also cloned.
    phase = Phase(
        PhaseConfig(phase=True, label_rule="random", random_bc_fraction=0.7),
        "lift",
        torch.as_tensor(_lift_observations(np.linspace(0.0, 1.0, 11))),
        capacity=30_000,
        discount=0.9,
        rng=np.random.default_rng(0),
    )
    xs = np.linspace(5.0, 6.0, 20_001)  # 20,000 actions
    label = phase.label(_lift_observations(xs))
    assert abs(label.bc.mean() - 0.7) < 0.01
    cloned_states = set(np.flatnonzero(label.bc))
    assert not cloned_states & set(label.centers.tolist())
    assert set(label.centers.tolist()) | cloned_states | {0} == set(range(len(xs)))


def test_short_runs_take_the_side_of_the_run_before():
    # Catches the hysteresis filter flipping the first run (the takeover's
    # side) or judging a run by its original rather than its absorbed neighbor.
    from rlpd.phase import _absorb_short_runs

    flags = np.array([0, 0, 1, 0, 0, 1, 1, 1, 0], bool)
    np.testing.assert_array_equal(_absorb_short_runs(flags, 3), [0, 0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(_absorb_short_runs(np.array([1, 0, 0, 0], bool), 3), [1, 0, 0, 0])
    np.testing.assert_array_equal(_absorb_short_runs(flags, 1), flags)


def test_on_route_shape_only_is_rejected_with_the_per_state_rule():
    # per_state already shapes every near state; the combination would be ambiguous.
    with pytest.raises(ValueError, match="on_route_shape_only"):
        _phase(label_rule="per_state", on_route_shape_only=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_min_distance_is_accurate_with_tf32_on():
    # Catches the matmul form of the distance running in TF32, whose rounding
    # would blur distances near epsilon, or losing the far-row sentinel.
    device = torch.device("cuda")
    generator = torch.Generator(device).manual_seed(0)
    points = torch.randn(5000, 5, device=device, generator=generator) * 3
    queries = points[:512] + 0.01 * torch.randn(512, 5, device=device, generator=generator)
    feature_set = FeatureSet(8000, 5, device)
    feature_set.add(points)
    exact = torch.cdist(queries, points, compute_mode="donot_use_mm_for_euclid_dist").min(-1).values

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")  # TF32, as training uses
    try:
        fast = feature_set.min_distance(queries)
    finally:
        torch.set_float32_matmul_precision(precision)

    torch.testing.assert_close(fast, exact, rtol=0, atol=2e-3)
    assert torch.get_float32_matmul_precision() == precision


def test_support_on_success_keeps_only_centers_of_episodes_that_succeeded():
    # Catches centers joining the support before their episode's outcome is
    # known, a failed episode's centers kept, a successful one's lost (it may
    # hold several interventions), or the default no longer adding at once.
    def support_xs(phase):
        return (phase.support.points[: len(phase.support), 0] * phase.feature_std[0] + phase.feature_mean[0]).numpy()

    phase = _phase(label_rule="all", support_on_success=True)
    phase.label(_lift_observations([5.0, 3.0, 4.0]))
    assert len(phase.support) == 0
    phase.end_episode(succeeded=False)
    assert len(phase.support) == 0
    phase.label(_lift_observations([5.0, 6.0]))
    phase.label(_lift_observations([7.0, 8.0, 9.0]))
    assert len(phase.support) == 0
    phase.end_episode(succeeded=True)
    np.testing.assert_allclose(support_xs(phase), [6.0, 8.0, 9.0], rtol=1e-5)
    phase.end_episode(succeeded=True)  # nothing pending: adds nothing twice
    assert len(phase.support) == 3
    plain = _phase(label_rule="all")
    plain.label(_lift_observations([5.0, 3.0, 4.0]))
    plain.end_episode(succeeded=False)
    np.testing.assert_allclose(support_xs(plain), [3.0, 4.0], rtol=1e-5)


def test_d_good_grows_and_changes_later_labels():
    # Catches add_good not reaching the reference set the labels use.
    phase = _phase()
    states = _lift_observations([5.0, 3.0])
    assert phase.label(states).case == "no_return"
    phase.add_good(_lift_observations([3.0]))
    assert phase.label(states).case == "split"


@pytest.mark.parametrize("kernel_width_multiple", [1.0, 3.0])
def test_potential_is_a_max_kernel_with_width_sigma(kernel_width_multiple):
    # Catches a sum instead of a max (density, not coverage), a kernel width
    # other than sigma = kernel_width_multiple * epsilon, or a nonzero
    # potential before any support exists.
    phase = _phase(shaping_scale=2.0, kernel_width_multiple=kernel_width_multiple)
    x_std = float(phase.feature_std[0])
    far = _lift_observations([5.0, 3.0])
    assert float(phase.potential(torch.as_tensor(far[:1]))[0]) == 0.0

    phase.label(_lift_observations([5.0, 3.0, 0.95, 0.95]))  # two centers at 0.95
    sigma = kernel_width_multiple * phase.epsilon * x_std  # in raw x units
    queries = torch.as_tensor(_lift_observations([0.95, 0.95 + sigma]))
    np.testing.assert_allclose(
        phase.potential(queries).numpy(), [2.0, 2.0 * math.exp(-0.5)], rtol=1e-5
    )


def test_kernel_width_leaves_the_labels_alone():
    # Catches sigma leaking into the switch rule, which must use epsilon.
    states = _lift_observations([5.0, 3.0, 0.95, 2.0, 0.5])
    narrow, wide = [_phase(kernel_width_multiple=m).label(states) for m in (1.0, 4.0)]
    assert (narrow.case, narrow.switch) == (wide.case, wide.switch)
    np.testing.assert_array_equal(narrow.bc, wide.bc)
    np.testing.assert_array_equal(narrow.centers, wide.centers)


def test_shaping_drops_the_next_potential_only_at_terminals():
    # Catches F ignoring the mask (bootstrapping a potential past success) or
    # zeroing it at timeouts too.
    phase = _phase()
    phase.label(_lift_observations([5.0, 3.0, 0.95]))  # center at 0.95
    s = torch.as_tensor(_lift_observations([5.0, 5.0]))
    s_next = torch.as_tensor(_lift_observations([0.95, 0.95]))
    shaping = phase.shaping(s, s_next, masks=torch.tensor([1.0, 0.0]))
    np.testing.assert_allclose(shaping.numpy(), [0.9, 0.0], atol=1e-6)


def test_standing_is_the_robots_own_local_success_rate():
    # Catches standing read from the demos (a state beside them where the
    # robot keeps failing must read low), a state far from its whole record
    # not reading 0, successes and failures swapped, a success's final state
    # left out, or that state changing D_good.
    phase = _phase()
    at = lambda *xs: _lift_observations(list(xs))
    assert float(phase.standing(torch.as_tensor(at(0.5)))[0]) == 0.0  # on the demos, but no record of its own
    good_before = len(phase.good)
    phase.add_good(at(0.5, 0.5, 0.5))  # succeeded three times from here
    phase.add_failed(at(0.5))  # and failed once
    phase.add_failed(at(3.0, 3.0))
    phase.add_succeeded(at(6.0)[0])
    standing = phase.standing(torch.as_tensor(at(0.5, 3.0, 6.0, 20.0)))
    #                                               3 of 4 + prior  only failures  1 + prior  nothing near
    np.testing.assert_allclose(standing.numpy(), [3 / 5, 0.0, 1 / 2, 0.0], atol=1e-4)
    assert len(phase.good) == good_before + 3


def test_states_before_a_takeover_count_as_part_of_a_failure_until_the_human_gives_up():
    # Catches a takeover counted as a full failure (stepping in whenever the
    # reading is low would keep it low), not counted at all (a spot where the
    # human always rescues would read as if the robot never failed there), or
    # a give-up not topping it up to a full failure.
    phase = _phase()
    at = lambda *xs: _lift_observations(list(xs))
    phase.add_good(at(0.5, 3.0))
    phase.add_failed(at(0.5, 3.0), weight=0.5)  # the human stepped in after both
    phase.add_failed(at(3.0), weight=0.5)  # and gave the second episode up
    standing = phase.standing(torch.as_tensor(at(0.5, 3.0)))
    np.testing.assert_allclose(standing.numpy(), [1 / 2.5, 1 / 3], atol=1e-4)


def test_recent_failures_count_nearby_failures_and_fade_with_age():
    # Catches failures far away counted, successes counted as failures, a
    # takeover's part-weight ignored, or failures that never fade (recall
    # would stay on for good wherever the robot once failed).
    phase = _phase(standing_half_life=2.0)
    at = lambda *xs: torch.as_tensor(_lift_observations(list(xs)))
    phase.add_failed(_lift_observations([0.5, 0.5]))
    phase.add_failed(_lift_observations([0.5]), weight=0.5)
    phase.add_good(_lift_observations([3.0, 3.0]))
    np.testing.assert_allclose(phase.recent_failures(at(0.5, 3.0, 20.0)).numpy(), [2.5, 0.0, 0.0], atol=1e-4)
    for _ in range(4):
        phase.end_episode(succeeded=False)
    np.testing.assert_allclose(phase.recent_failures(at(0.5)).numpy(), [2.5 / 4], atol=1e-4)


def test_recent_standing_fades_old_evidence_and_falls_back_on_the_past():
    # Catches the recent reading ignoring age (a robot that has since learned
    # a spot would keep reading low there), reading 0 where there is no
    # recent evidence (it would ask for help where it has long been fine), or
    # the all-time reading fading too.
    phase = _phase(standing_half_life=1.0)
    at = lambda *xs: torch.as_tensor(_lift_observations(list(xs)))
    phase.add_failed(_lift_observations([0.5, 0.5, 0.5]))  # failed here three times
    phase.add_good(_lift_observations([3.0, 3.0, 3.0, 3.0]))  # and succeeded from there four times
    for _ in range(20):
        phase.end_episode(succeeded=False)  # long ago
    np.testing.assert_allclose(phase.standing(at(0.5, 3.0), recent=True).numpy(), [0.0, 0.8], atol=1e-4)
    phase.add_good(_lift_observations([0.5]))  # now it succeeds from the first spot
    np.testing.assert_allclose(phase.standing(at(0.5, 3.0)).numpy(), [1 / 5, 4 / 5], atol=1e-4)
    # One recent success against faded failures: (1 + prior * 0.2) / (1 + 0 + prior).
    np.testing.assert_allclose(phase.standing(at(0.5, 3.0), recent=True).numpy(), [0.6, 0.8], atol=1e-4)


def test_leave_cost_charges_each_step_that_ends_beyond_the_margin():
    # Catches a charge inside the margin, one refunded on the way back (as a
    # potential would), a missing cap, or charging the state left instead of
    # the one reached. Epsilon is 0.2 in x and the demos end at x = 1.
    phase = _phase(shaping_scale=0.0, leave_cost=0.1, leave_margin=2.0, leave_cap=5.0)
    s = torch.as_tensor(_lift_observations([0.5, 0.5, 0.5, 5.0]))
    s_next = torch.as_tensor(_lift_observations([0.95, 1.5, 5.0, 0.5]))
    charge = phase.shaping(s, s_next, masks=torch.ones(4))
    #                                          inside  0.5 eps beyond  capped  back inside
    np.testing.assert_allclose(charge.numpy(), [0.0, -0.05, -0.5, 0.0], atol=1e-4)
    with pytest.raises(ValueError):
        _phase(leave_cost=-1.0)


def test_shaping_enters_the_critic_target_as_extra_reward():
    # Catches shaping that is computed but never reaches the critic, or that
    # enters with the wrong sign or discount.
    buffer = TransitionBuffer(5, 2, 32, torch.device("cpu"))
    rng = np.random.default_rng(0)
    for _ in range(32):
        buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 1.0, 1.0, rng.normal(size=5))
    shifted = TransitionBuffer(5, 2, 32, torch.device("cpu"))
    shifted.rows.copy_(buffer.rows)
    shifted.rows[:, 5 + 2] += 0.7  # reward column
    shifted._num_added = 32
    shifted._size.fill_(32)

    def critic_after_update(source, shaping):
        torch.manual_seed(0)
        agent = RLPDAgent(5, 2, SMALL, torch.device("cpu"), shaping=shaping)
        torch.manual_seed(1)
        agent.update(sample_mixed(None, source, 0, 16, num_minibatches=2))
        return agent.critic.state_dict()

    shaped = critic_after_update(buffer, lambda s, s_next, masks: torch.full_like(masks, 0.7))
    plain = critic_after_update(shifted, None)
    for name, value in shaped.items():
        torch.testing.assert_close(value, plain[name])


def test_bc_is_diluted_by_rows_without_a_label():
    # Catches BC averaged over the labeled rows only, which would remove
    # PHASE's decay by dilution and make bc_weight mean something else.
    config = AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=1.0, bc_loss="mse")
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    buffer = TransitionBuffer(5, 2, 8, torch.device("cpu"))
    rows = [buffer.add(np.ones(5), [0.5, -0.5], 0.0, 1.0, np.ones(5)) for _ in range(8)]
    observations = torch.ones(8, 5)

    buffer.set_bc(rows)
    all_labeled, _ = agent._actor_loss_terms(observations, buffer.split(buffer.rows))
    buffer.rows[rows[:6], -1] = 0.0
    quarter_labeled, _ = agent._actor_loss_terms(observations, buffer.split(buffer.rows))

    torch.testing.assert_close(quarter_labeled["bc"], all_labeled["bc"] / 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_graph_replay_sees_support_added_after_recording():
    # Catches the potential being frozen into the CUDA graph at recording
    # time, so shaping would stay at its (empty-support) value all run.
    device = torch.device("cuda")
    phase = _phase(device)
    buffer = TransitionBuffer(OBS_DIM, 7, 16, device)
    for x in np.linspace(0.0, 1.0, 16):
        observation = _lift_observations([x])[0]
        buffer.add(observation, np.zeros(7), 0.0, 1.0, observation)
    agent = RLPDAgent(OBS_DIM, 7, SMALL, device, shaping=phase.shaping)
    replay = capture_cuda_graph(lambda: agent.update(sample_mixed(None, buffer, 0, 16, 2)))

    assert replay()["shaping_abs"].item() == 0.0
    phase.label(_lift_observations([5.0, 3.0, 0.5]))
    assert replay()["shaping_abs"].item() > 0.0


def test_scanned_rows_grow_to_cover_the_set():
    # Catches added points falling outside the rows queries scan, which would
    # silently drop shaping centers or D_good states once the set grows.
    feature_set = FeatureSet(5000, 2, torch.device("cpu"))
    assert feature_set.active == 1024
    feature_set.add(torch.zeros(1500, 2))
    feature_set.add(torch.full((1, 2), 7.0))
    assert feature_set.active == 2048
    assert feature_set.min_distance(torch.full((1, 2), 7.0)).item() == 0.0
    feature_set.add(torch.zeros(3000, 2))
    assert feature_set.active == 5000  # capped at capacity


def test_median_nearest_neighbor_distance_in_blocks_matches_the_full_matrix():
    # Catches the block-wise version (needed for large demo sets) masking the
    # wrong entries across block boundaries, with or without groups.
    from rlpd.phase import _median_nearest_neighbor_distance
    torch.manual_seed(0)
    points = torch.randn(5000, 3)
    groups = torch.randint(0, 7, (5000,))
    full = torch.cdist(points, points)
    expected_plain = full.clone().fill_diagonal_(float("inf")).min(dim=1).values.median().item()
    expected_groups = full.masked_fill(groups[:, None] == groups[None, :], float("inf")).min(dim=1).values.median().item()
    assert abs(_median_nearest_neighbor_distance(points) - expected_plain) < 1e-5
    assert abs(_median_nearest_neighbor_distance(points, groups) - expected_groups) < 1e-5
