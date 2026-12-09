"""Checks demo loading, the replay buffer, and RLPD's batch mixing."""

import h5py
import numpy as np
import pytest
import torch

from rlpd.data import RowIndex, TransitionBuffer, load_demo_buffer, sample_mixed
from rlpd.env import OBS_KEYS, flatten_observation

OBS_DIMS = {"object": 3, "robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2}


def _write_demo(group, rewards, rng):
    num_steps = len(rewards)
    for obs_group in ("obs", "next_obs"):
        for key, dim in OBS_DIMS.items():
            group.create_dataset(f"{obs_group}/{key}", data=rng.normal(size=(num_steps, dim)))
        # A key outside OBS_KEYS, which must be ignored.
        group.create_dataset(f"{obs_group}/robot0_joint_vel", data=rng.normal(size=(num_steps, 7)))
    actions = rng.uniform(-1, 1, (num_steps, 7))
    actions[:, -1] = rng.choice([-1.0, 1.0], num_steps)  # the gripper, as in Robomimic
    group.create_dataset("actions", data=actions)
    group.create_dataset("rewards", data=np.asarray(rewards, dtype=np.float64))


def test_demos_end_at_first_success(tmp_path):
    # Catches demos running past the success step, which RobomimicEnv never
    # produces online, success not being terminal, and demo actions at exactly
    # +-1, where the tanh policy's log-probability is infinite.
    path = tmp_path / "demos.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        # demo_10 sorts before demo_2 as a string; transitions follow numeric order.
        _write_demo(f.create_group("data/demo_2"), [0, 0, 0, 1, 1], rng)
        _write_demo(f.create_group("data/demo_10"), [0, 0, 0], rng)  # never succeeds

    buffer = load_demo_buffer(str(path), success_reward=10.0, device=torch.device("cpu"))
    transitions = buffer.split(buffer.rows)

    np.testing.assert_array_equal(transitions.rewards, [0, 0, 0, 10, 0, 0, 0])
    np.testing.assert_array_equal(transitions.masks, [1, 1, 1, 0, 1, 1, 1])
    # By default demos are not interventions, so they get no Q-OIL bonus.
    assert (transitions.interventions == 0).all()
    assert (transitions.actions.abs() < 1).all()
    with h5py.File(path) as f:
        demo = f["data/demo_2"]
        expected_obs = flatten_observation({k: demo["obs"][k][:4] for k in OBS_KEYS})
        expected_next = flatten_observation({k: demo["next_obs"][k][:4] for k in OBS_KEYS})
    # The buffer stores float32.
    np.testing.assert_allclose(transitions.observations[:4], expected_obs, rtol=1e-6)
    np.testing.assert_allclose(transitions.next_observations[:4], expected_next, rtol=1e-6)


def test_filter_key_keeps_only_the_masked_demos(tmp_path):
    # Catches a filter that keeps the wrong demos (e.g. another operator's)
    # or silently loads everything when the mask is missing.
    path = tmp_path / "demos.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        _write_demo(f.create_group("data/demo_1"), [0, 1], rng)
        _write_demo(f.create_group("data/demo_2"), [0, 0, 1], rng)
        _write_demo(f.create_group("data/demo_3"), [0, 0, 0, 1], rng)
        f.create_dataset("mask/operator_a", data=np.array([b"demo_3", b"demo_1"]))

    buffer = load_demo_buffer(str(path), 10.0, torch.device("cpu"), filter_key="operator_a")

    np.testing.assert_array_equal(buffer.split(buffer.rows).rewards, [0, 10, 0, 0, 0, 10])
    import pytest

    with pytest.raises(ValueError, match="no mask"):
        load_demo_buffer(str(path), 10.0, torch.device("cpu"), filter_key="operator_b")


def test_num_demos_keeps_the_first_demos_in_numeric_order(tmp_path):
    # Catches num_demos picking demos in string order (demo_10 before demo_2)
    # or ignoring the limit.
    path = tmp_path / "demos.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        _write_demo(f.create_group("data/demo_2"), [0, 1], rng)
        _write_demo(f.create_group("data/demo_10"), [0, 0, 0], rng)

    buffer = load_demo_buffer(str(path), 10.0, torch.device("cpu"), num_demos=1)

    np.testing.assert_array_equal(buffer.split(buffer.rows).rewards, [0, 10])


def _buffer_with(values, capacity, obs_dim=2, action_dim=1):
    """A buffer whose i-th added transition has every field equal to values[i],
    except the intervention and BC flags, which are 1."""
    buffer = TransitionBuffer(obs_dim, action_dim, capacity, torch.device("cpu"))
    for v in values:
        buffer.add(
            np.full(obs_dim, v), np.full(action_dim, v), v, v, np.full(obs_dim, v),
            intervention=True, bc=True,
        )
    return buffer


def test_fields_round_trip_through_rows():
    # Catches column slices that disagree between add() and split().
    buffer = TransitionBuffer(2, 3, 4, torch.device("cpu"))
    buffer.add(
        np.array([1, 2]), np.array([3, 4, 5]), 6.0, 0.0, np.array([7, 8]), intervention=True
    )

    batch = buffer.split(buffer.rows[:1])

    np.testing.assert_array_equal(batch.observations[0], [1, 2])
    np.testing.assert_array_equal(batch.actions[0], [3, 4, 5])
    assert batch.rewards[0] == 6 and batch.masks[0] == 0 and batch.interventions[0] == 1
    np.testing.assert_array_equal(batch.next_observations[0], [7, 8])
    assert batch.bc[0] == 0


def test_bc_labels_set_after_adding_reach_only_those_rows():
    # Catches PHASE's after-the-fact labels landing on the wrong rows or in
    # the wrong column (e.g. overwriting next_observation).
    buffer = TransitionBuffer(2, 1, 4, torch.device("cpu"))
    rows = [buffer.add(np.full(2, v), [0.5], 0.0, 1.0, np.full(2, v + 1)) for v in range(3)]

    buffer.set_bc(rows[:2])

    batch = buffer.split(buffer.rows[:3])
    np.testing.assert_array_equal(batch.bc, [1, 1, 0])
    np.testing.assert_array_equal(batch.next_observations[:, 0], [1, 2, 3])


def test_takeover_columns_reach_only_their_rows_and_leave_the_others_in_place():
    # Catches the takeover columns shifting bc or the return (set_returns
    # writing into them, split reading the wrong columns), a takeover written
    # to rows outside it, or rows saved without the columns failing to split.
    buffer = TransitionBuffer(3, 2, 6, torch.device("cpu"), with_returns=True, with_takeovers=True)
    for i in range(5):
        buffer.add(np.full(3, i), np.full(2, 0.1 * i), 0.0, 1.0, np.full(3, i + 1.0), intervention=i in (1, 2, 3))
    buffer.set_bc([2])
    buffer.set_returns([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0])
    buffer.set_takeover([1, 2, 3], np.full(3, 1.0), np.full(3, 4.0))
    batch = buffer.split(buffer.rows[:5])
    torch.testing.assert_close(batch.takeover_steps, torch.tensor([0.0, 3.0, 3.0, 3.0, 0.0]))
    torch.testing.assert_close(batch.takeover_start[1:4], torch.ones(3, 3))
    torch.testing.assert_close(batch.takeover_end[1:4], torch.full((3, 3), 4.0))
    assert not batch.takeover_start[[0, 4]].any() and not batch.takeover_end[[0, 4]].any()
    torch.testing.assert_close(batch.bc, torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(batch.returns[:4], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.isnan(batch.returns[4])
    torch.testing.assert_close(batch.next_observations[:, 0], torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
    # Narrower saved rows split to "no takeover"; an impossible width is refused.
    narrow = buffer.split(buffer.rows[:5, : 2 * 3 + 2 + 5])
    torch.testing.assert_close(narrow.returns[:4], batch.returns[:4])
    assert not narrow.takeover_steps.any() and narrow.takeover_start.shape == (5, 3)
    with pytest.raises(ValueError, match="columns"):
        buffer.split(buffer.rows[:5, :-1])
    with pytest.raises(ValueError, match="with_returns"):
        TransitionBuffer(3, 2, 6, torch.device("cpu"), with_takeovers=True)


def test_sampling_only_returns_filled_rows():
    # Catches indices reaching unfilled rows (all zeros here) while the buffer
    # is partly full, and the ring buffer not overwriting its oldest rows.
    partly_full = _buffer_with([1.0] * 3, capacity=100)
    assert (partly_full.sample_rows((10_000,)) == 1.0).all()

    wrapped = _buffer_with([1.0, 2.0, 3.0, 4.0, 5.0], capacity=3)
    assert len(wrapped) == 3
    assert set(wrapped.sample_rows((1_000,))[:, 0].tolist()) == {3.0, 4.0, 5.0}


def test_each_minibatch_gets_the_same_demo_online_mix():
    # Catches minibatches that are all demos or all online, which per-minibatch
    # critic updates would then see as alternating data sources.
    demos, online = _buffer_with([0.0], 1), _buffer_with([1.0], 1)

    batch = sample_mixed(demos, online, 3, 5, num_minibatches=4)

    assert batch.rewards.shape == (4, 8)
    assert (batch.rewards.sum(dim=1) == 5).all()


def test_row_index_samples_only_listed_rows_and_can_keep_to_the_latest():
    # Catches sampling of unlisted rows, of slots not yet filled, or "recent"
    # reaching further back than asked.
    index = RowIndex(10, torch.device("cpu"))
    assert set(index.sample((50,)).tolist()) == {0}  # nothing listed yet
    index.add([7, 3])
    index.add([5, 9, 2])
    assert set(index.sample((400,)).tolist()) == {7, 3, 5, 9, 2}
    assert set(index.sample((400,), recent=2).tolist()) == {9, 2}
    assert set(index.sample((400,), recent=50).tolist()) == {7, 3, 5, 9, 2}


def test_focus_rows_are_drawn_from_the_listed_online_rows_after_the_others():
    # Catches the focus share taken from the whole buffer, placed among the
    # demo rows (the agent counts on the demos coming first), or changing
    # the minibatch size.
    demos = _buffer_with([1.0] * 4, 4)
    online = _buffer_with([float(i) for i in range(6)], 6)  # row i has every field equal to i
    focus = RowIndex(6, torch.device("cpu"))
    focus.add([4, 5])
    batch = sample_mixed(demos, online, 2, 3, num_minibatches=5, focus=focus, focus_per_minibatch=3)
    assert batch.rewards.shape == (5, 8)
    assert (batch.rewards[:, :2] == 1.0).all()
    assert set(batch.rewards[:, 5:].flatten().tolist()) <= {4.0, 5.0}


def test_demos_as_interventions_are_flagged_and_leave_room(tmp_path):
    # Catches --demos_as_interventions not flagging the demos (no bonus, and
    # BC would drop them) or a D_int too small for the online interventions.
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        _write_demo(f.create_group("data/demo_1"), [0, 0, 1], np.random.default_rng(0))

    buffer = load_demo_buffer(
        str(path), 10.0, torch.device("cpu"), as_interventions=True, extra_capacity=5
    )
    assert len(buffer) == 3 and buffer.capacity == 8
    assert (buffer.split(buffer.rows[:3]).interventions == 1).all()
    buffer.add(np.zeros(12), np.zeros(7), 0.0, 1.0, np.zeros(12), intervention=True)
    assert len(buffer) == 4


def test_a_stored_reward_can_be_charged_afterwards_without_touching_other_rows():
    # Catches the charge landing on another row or another column (a cost
    # learned only later, such as a request for help or a give-up, is taken
    # off the reward of the robot step that led to it).
    buffer = _buffer_with([1.0, 2.0, 3.0], 3)
    before = buffer.rows.clone()
    buffer.add_reward(1, -5.0)
    batch = buffer.split(buffer.rows)
    assert batch.rewards.tolist() == [1.0, -3.0, 3.0]
    changed = (buffer.rows != before).nonzero().tolist()
    assert len(changed) == 1 and changed[0][0] == 1


def test_a_stored_step_can_be_made_a_termination_afterwards_without_touching_anything_else():
    # Catches the wrong row or column being changed (an episode a supervisor
    # ends is marked on the robot's last own step, stored some steps earlier).
    buffer = _buffer_with([1.0, 2.0, 3.0], 3)
    before = buffer.rows.clone()
    buffer.set_terminal(1)
    batch = buffer.split(buffer.rows)
    assert batch.masks.tolist() == [1.0, 0.0, 3.0] and batch.rewards.tolist() == [1.0, 2.0, 3.0]
    changed = (buffer.rows != before).nonzero().tolist()
    assert len(changed) == 1 and changed[0][0] == 1


def test_raising_cloning_weight_touches_only_cloned_rows_and_respects_the_cap():
    # Catches a robot row becoming cloned because a takeover near it was
    # boosted, a weight raised past the cap, or other rows or columns changed.
    buffer = TransitionBuffer(2, 1, 4, torch.device("cpu"))
    for cloned in (True, False, True, True):
        buffer.add(np.zeros(2), np.zeros(1), 0.0, 1.0, np.zeros(2), intervention=cloned, bc=cloned)
    before = buffer.rows.clone()
    buffer.raise_bc([0, 1], 1.0, cap=4.0)
    buffer.raise_bc([0], 5.0, cap=4.0)
    batch = buffer.split(buffer.rows)
    assert batch.bc.tolist() == [4.0, 0.0, 1.0, 1.0]
    changed = (buffer.rows != before).nonzero().tolist()
    assert changed == [[0, buffer.rows.shape[1] - 1]]


def test_mixed_batches_without_demos_draw_the_focus_share_from_the_listed_rows_only():
    # The live Can setting: no demo rows in the batch, half of it from the
    # session's human steps. Catches demo rows leaking in, or the focus share
    # drawing unlisted (robot) rows.
    device = torch.device("cpu")
    demos = TransitionBuffer(2, 1, 8, device)
    online = TransitionBuffer(2, 1, 40, device)
    for _ in range(8):
        demos.add(np.full(2, -1.0), np.zeros(1), 0.0, 1.0, np.full(2, -1.0))
    human_rows = RowIndex(40, device)
    for step in range(40):
        human = step % 4 == 0
        row = online.add(np.full(2, float(step)), np.zeros(1), 0.0, 1.0, np.full(2, float(step)), intervention=human, bc=human)
        if human:
            human_rows.add([row])

    batch = sample_mixed(demos, online, 0, 6, 5, human_rows, 6)

    assert batch.observations.shape == (5, 12, 2)
    assert (batch.observations >= 0).all()  # no demo row
    assert (batch.interventions[:, 6:] == 1).all()  # the focus share is human steps
    assert (batch.interventions[:, :6] == 0).any()  # the rest is drawn from everything


def test_focus_share_before_any_listed_row_is_drawn_from_the_whole_buffer():
    # Catches the focus share being row 0 repeated until the first takeover
    # (half of every batch, with --offline_ratio=0 --intervention_ratio=0.5).
    device = torch.device("cpu")
    online = TransitionBuffer(2, 1, 40, device)
    for step in range(40):
        online.add(np.full(2, float(step)), np.zeros(1), 0.0, 1.0, np.full(2, float(step)))
    empty = RowIndex(40, device)

    batch = sample_mixed(None, online, 0, 4, 3, empty, 60)

    assert len(torch.unique(batch.observations[:, 4:, 0])) > 20


def test_demo_actions_can_be_cut_to_position_and_gripper(tmp_path):
    # Catches the demo buffer keeping 7-number actions (it is concatenated with
    # a 4-number online buffer) or keeping the wrong entries.
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        _write_demo(f.create_group("data/demo_0"), [0, 0, 1], np.random.default_rng(0))
    full = load_demo_buffer(str(path), 10.0, torch.device("cpu"))
    cut = load_demo_buffer(str(path), 10.0, torch.device("cpu"), action_entries=(0, 1, 2, 6))
    full_actions = full.split(full.rows[: len(full)]).actions
    cut_actions = cut.split(cut.rows[: len(cut)]).actions
    assert cut_actions.shape == (len(full), 4)
    torch.testing.assert_close(cut_actions, full_actions[:, [0, 1, 2, 6]])
