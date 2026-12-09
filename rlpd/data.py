"""Transition storage on the training device, and Robomimic demo loading."""

from typing import NamedTuple, Optional, Sequence

import h5py
import numpy as np
import torch

from rlpd.env import OBS_KEYS, flatten_observation


class Batch(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    # 0 where the episode truly terminated (success), so the target does not
    # bootstrap; time-limit truncations keep 1.
    masks: torch.Tensor
    # 1 where a (synthetic) human chose the action, else 0.
    interventions: torch.Tensor
    next_observations: torch.Tensor
    # 1 where the BC term clones the action, else 0: every intervention for
    # Q-OIL's D_int, PHASE's recovery actions in the main buffer. Above 1
    # where the action is cloned harder (TransitionBuffer.raise_bc): the
    # value is the row's cloning weight.
    bc: torch.Tensor
    # The discounted return actually collected from this row to the end of
    # its episode, for self-imitation (--sil); NaN where unknown (the
    # episode is still running, or the buffer does not track returns).
    returns: torch.Tensor
    # The takeover (a maximal run of human-controlled steps) the row belongs
    # to, filled in when it ends: its first state, its handback state (the
    # one after its last action) and its number of actions. All zeros (so
    # takeover_steps 0) for rows outside a finished takeover, or when the
    # buffer does not track takeovers.
    takeover_start: torch.Tensor
    takeover_end: torch.Tensor
    takeover_steps: torch.Tensor


class TransitionBuffer:
    """A fixed-capacity ring buffer of transitions, kept on `device`.

    Each transition is one row [observation | action | reward | mask |
    intervention | next_observation | bc], plus a return column with
    with_returns, and after it, with with_takeovers (which needs
    with_returns), [takeover start state | takeover handback state |
    takeover steps], so sampling a batch is a single gather. bc and the
    later columns come last so that buffers saved before them keep their
    column positions (scripts/imitation_analysis.py reads them). The fill level
    is also kept on the device, so sampling never waits on the host and can be
    recorded into a CUDA graph.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        capacity: int,
        device: torch.device,
        with_returns: bool = False,
        with_takeovers: bool = False,
    ):
        if with_takeovers and not with_returns:
            # split() tells the layouts apart by row width alone.
            raise ValueError("with_takeovers needs with_returns (the takeover columns follow the return column)")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.with_returns = with_returns
        self.with_takeovers = with_takeovers
        self._bc_column = 2 * obs_dim + action_dim + 3
        self._returns_column = self._bc_column + 1
        # The takeover's start state, handback state and steps.
        self._takeover_width = (2 * obs_dim + 1) if with_takeovers else 0
        width = self._bc_column + 1 + int(with_returns) + self._takeover_width
        self.rows = torch.zeros((capacity, width), device=device)
        if with_returns:
            self.rows[:, self._returns_column] = float("nan")
        self._num_added = 0
        # float64 so that rand * size stays below size for any realistic capacity.
        self._size = torch.zeros((), dtype=torch.float64, device=device)

    def __len__(self) -> int:
        return min(self._num_added, self.capacity)

    def add(
        self,
        observation,
        action,
        reward: float,
        mask: float,
        next_observation,
        intervention: bool = False,
        bc: bool = False,
    ) -> int:
        """Adds one transition and returns its row index."""
        row = np.concatenate(
            [observation, action, [reward, mask, float(intervention)], next_observation, [float(bc)]]
            + ([[np.nan]] if self.with_returns else [])
            + ([np.zeros(self._takeover_width)] if self.with_takeovers else [])
        )
        index = self._num_added % self.capacity
        self.rows[index] = torch.from_numpy(row.astype(np.float32))
        self._num_added += 1
        self._size.fill_(len(self))
        return index

    def add_reward(self, index: int, amount: float):
        """Adds amount to the stored reward of the row at index (from add)."""
        self.rows[index, self.obs_dim + self.action_dim] += amount

    def set_terminal(self, index: int):
        """Makes the row at index (from add) a true termination: its target
        no longer counts anything after it."""
        self.rows[index, self.obs_dim + self.action_dim + 1] = 0.0

    def set_bc(self, indices):
        """Marks the rows at these indices (from add) for BC, e.g. once
        PHASE has labeled the intervention they belong to."""
        self.rows[torch.as_tensor(indices, dtype=torch.long), self._bc_column] = 1.0

    def raise_bc(self, indices, amount: float, cap: float):
        """Raises the cloning weight (the bc column) of the cloned rows among
        these indices (from add) by amount, to at most cap. Rows not marked
        for cloning stay unmarked."""
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.rows.device)
        weights = self.rows[indices, self._bc_column]
        self.rows[indices, self._bc_column] = torch.where(weights > 0, (weights + amount).clamp(max=cap), weights)

    def set_returns(self, indices, returns):
        """Records the discounted returns collected from these rows (from
        add) to the end of their episode, once it has ended."""
        assert self.with_returns
        self.rows[torch.as_tensor(indices, dtype=torch.long), self._returns_column] = torch.as_tensor(
            np.asarray(returns, dtype=np.float32), device=self.rows.device
        )

    def set_takeover(self, indices, start, end):
        """Records, on the rows of one finished takeover (indices from add,
        one per human action), its first state, its handback state and its
        number of actions."""
        assert self.with_takeovers
        values = np.concatenate([start, end, [float(len(indices))]]).astype(np.float32)
        self.rows[torch.as_tensor(indices, dtype=torch.long), self._returns_column + 1 :] = torch.as_tensor(
            values, device=self.rows.device
        )

    def add_many(
        self,
        observations,
        actions,
        rewards,
        masks,
        next_observations,
        interventions: bool = False,
        bc: bool = False,
    ):
        """Fills an empty buffer with arrays of transitions (one per row),
        such as demonstrations, all flagged as interventions (and for BC) or none."""
        assert self._num_added == 0 and len(rewards) <= self.capacity
        bc = np.full_like(rewards, float(bc))
        interventions = np.full_like(rewards, float(interventions))
        columns = [
            observations,
            actions,
            rewards[:, None],
            masks[:, None],
            interventions[:, None],
            next_observations,
            bc[:, None],
        ]
        if self.with_returns:
            columns.append(np.full_like(rewards, np.nan)[:, None])
        if self.with_takeovers:
            columns.append(np.zeros((len(rewards), self._takeover_width), dtype=np.float32))
        rows = np.concatenate(columns, axis=1)
        self.rows[: len(rows)] = torch.from_numpy(rows.astype(np.float32))
        self._num_added = len(rows)
        self._size.fill_(len(self))

    def sample_rows(self, shape) -> torch.Tensor:
        """Uniformly samples filled rows with replacement; returns (*shape, width)."""
        indices = (torch.rand(shape, dtype=torch.float64, device=self.rows.device) * self._size).long()
        return self.rows[indices]

    def split(self, rows: torch.Tensor) -> Batch:
        """rows as a Batch. The layout is read from the rows' own width (not
        this buffer's), so saved rows with or without the return and takeover
        columns can be split by any buffer of the same dimensions."""
        o, a = self.obs_dim, self.action_dim
        base = 2 * o + a + 4
        extra = rows.shape[-1] - base
        if extra not in (0, 1, 2 * o + 2):
            raise ValueError(f"rows have {rows.shape[-1]} columns, which is no layout for obs_dim {o}, action_dim {a}")
        has_takeovers = extra == 2 * o + 2
        return Batch(
            observations=rows[..., :o],
            actions=rows[..., o : o + a],
            rewards=rows[..., o + a],
            masks=rows[..., o + a + 1],
            interventions=rows[..., o + a + 2],
            next_observations=rows[..., o + a + 3 : 2 * o + a + 3],
            bc=rows[..., 2 * o + a + 3],
            returns=rows[..., base] if extra > 0 else torch.full_like(rows[..., o + a], float("nan")),
            takeover_start=rows[..., base + 1 : base + 1 + o] if has_takeovers else torch.zeros_like(rows[..., :o]),
            takeover_end=rows[..., base + 1 + o : base + 1 + 2 * o] if has_takeovers
            else torch.zeros_like(rows[..., :o]),
            takeover_steps=rows[..., base + 1 + 2 * o] if has_takeovers else torch.zeros_like(rows[..., o + a]),
        )


class RowIndex:
    """A growing list of row indices of a TransitionBuffer (e.g. its human
    steps), kept on the device so that sampling from it can be recorded into
    a CUDA graph."""

    def __init__(self, capacity: int, device: torch.device):
        self._indices = torch.zeros(capacity, dtype=torch.long, device=device)
        self._num_added = 0
        self._size = torch.zeros((), dtype=torch.float64, device=device)

    def __len__(self) -> int:
        return self._num_added

    def add(self, indices):
        end = self._num_added + len(indices)
        self._indices[self._num_added : end] = torch.as_tensor(indices, dtype=torch.long)
        self._num_added = end
        self._size.fill_(end)

    def sample(self, shape, recent: int = 0, fallback_size: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Uniformly samples listed indices with replacement, from the last
        `recent` of them (0: from all). While nothing is listed it returns
        index 0, or with fallback_size (a 0-dim tensor, e.g. the buffer's
        filled size) uniform indices below it, so that a batch drawn before
        the first listed row is not one row repeated."""
        span = self._size.clamp(max=recent) if recent > 0 else self._size
        draw = torch.rand(shape, dtype=torch.float64, device=self._indices.device)
        listed = self._indices[(self._size.long() - 1 - (draw * span).long()).clamp(min=0)]
        if fallback_size is None:
            return listed
        return torch.where(self._size > 0, listed, (draw * fallback_size).long())


def discounted_returns(rewards, masks, discount: float) -> np.ndarray:
    """Each step's discounted return to the end of one episode, without
    bootstrapping past its last step (a truncated episode's return counts only
    the rewards it collected). masks are 0 at true terminations."""
    returns = np.zeros(len(rewards), dtype=np.float64)
    following = 0.0
    for t in reversed(range(len(rewards))):
        following = rewards[t] + discount * masks[t] * following
        returns[t] = following
    return returns


def sample_mixed(
    demos: Optional[TransitionBuffer],
    online: TransitionBuffer,
    demos_per_minibatch: int,
    online_per_minibatch: int,
    num_minibatches: int,
    focus: Optional[RowIndex] = None,
    focus_per_minibatch: int = 0,
    focus_recent: int = 0,
) -> Batch:
    """RLPD's symmetric sampling: every minibatch has the same demo/online mix.
    With focus (a list of online rows), focus_per_minibatch further rows of
    each minibatch are drawn from that list (its last focus_recent entries;
    0: all of it), after the demo and online rows.

    Fields have shape (num_minibatches, minibatch_size, ...); the agent runs
    one critic update per minibatch.
    """
    parts = []
    if demos_per_minibatch > 0:
        parts.append(demos.sample_rows((num_minibatches, demos_per_minibatch)))
    if online_per_minibatch > 0:
        parts.append(online.sample_rows((num_minibatches, online_per_minibatch)))
    if focus_per_minibatch > 0:
        parts.append(online.rows[focus.sample((num_minibatches, focus_per_minibatch), focus_recent, online._size)])
    return online.split(torch.cat(parts, dim=1))


def _demo_names(data_group: h5py.Group) -> list:
    return sorted(data_group.keys(), key=lambda name: int(name.split("_")[1]))


def load_demo_buffer(
    dataset_path: str,
    success_reward: float,
    device: torch.device,
    num_demos: Optional[int] = None,
    eps: float = 1e-5,
    as_interventions: bool = False,
    extra_capacity: int = 0,
    filter_key: Optional[str] = None,
    with_returns: bool = False,
    with_takeovers: bool = False,
    action_entries: Optional[Sequence[int]] = None,
) -> TransitionBuffer:
    """Robomimic demos as a TransitionBuffer of (s, a, r, s') transitions in
    RobomimicEnv's MDP: the first num_demos in the file's numeric order, or
    all of them when None. filter_key restricts them to one of the file's
    masks first (e.g. "better_operator_1" in the multi-human datasets). as_interventions flags them as interventions,
    which Q-OIL's BC term clones; extra_capacity leaves room for that many
    more transitions. action_entries keeps only those entries of each action
    (e.g. env.POSITION_AND_GRIPPER for an env without rotation actions).

    RobomimicEnv ends an episode at the first success, so each demo is cut
    there: that step becomes terminal with reward success_reward, and the
    steps after it (the demo keeps recording while the task stays solved) are
    dropped. Demos that never succeed are kept whole, without a terminal step.
    """
    columns = {k: [] for k in ("observations", "actions", "rewards", "masks", "next_observations")}
    with h5py.File(dataset_path, "r") as f:
        data = f["data"]
        names = _demo_names(data)
        if filter_key is not None:
            if "mask" not in f or filter_key not in f["mask"]:
                raise ValueError(f"{dataset_path} has no mask {filter_key!r}")
            kept = {name.decode() for name in f["mask"][filter_key][:]}
            names = [name for name in names if name in kept]
        if num_demos is not None:
            if not 0 < num_demos <= len(names):
                raise ValueError(f"num_demos={num_demos}, but the dataset has {len(names)} demos")
            names = names[:num_demos]
        for name in names:
            demo = data[name]
            success_steps = np.flatnonzero(demo["rewards"][:] > 0)
            succeeded = len(success_steps) > 0
            num_steps = success_steps[0] + 1 if succeeded else len(demo["actions"])

            rewards = np.zeros(num_steps, dtype=np.float32)
            masks = np.ones(num_steps, dtype=np.float32)
            if succeeded:
                rewards[-1] = success_reward
                masks[-1] = 0.0

            columns["observations"].append(
                flatten_observation({k: demo["obs"][k][:num_steps] for k in OBS_KEYS})
            )
            columns["next_observations"].append(
                flatten_observation({k: demo["next_obs"][k][:num_steps] for k in OBS_KEYS})
            )
            columns["actions"].append(demo["actions"][:num_steps].astype(np.float32))
            columns["rewards"].append(rewards)
            columns["masks"].append(masks)

    t = {k: np.concatenate(v) for k, v in columns.items()}
    # Keeps demo actions strictly inside the tanh policy's support; the
    # gripper action is always exactly -1 or 1 in these demos.
    t["actions"] = np.clip(t["actions"], -1 + eps, 1 - eps)
    if action_entries is not None:
        t["actions"] = t["actions"][:, list(action_entries)]
    obs_dim, action_dim = t["observations"].shape[1], t["actions"].shape[1]
    # with_returns and with_takeovers only match the online buffer's row
    # width (the two are concatenated into minibatches); demo rows are never
    # self-imitated and belong to no takeover.
    buffer = TransitionBuffer(
        obs_dim, action_dim, len(t["rewards"]) + extra_capacity, device, with_returns, with_takeovers
    )
    buffer.add_many(**t, interventions=as_interventions, bc=as_interventions)
    return buffer
