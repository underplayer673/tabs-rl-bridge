"""Recurrent macro-DQN trainer for TABS RL Bridge.

Features:
- CUDA/CPU Dueling Double DQN with small GRU memory.
- Macro actions instead of raw single keys.
- Prioritized replay + n-step returns.
- Human demo recording and supervised pretrain.
- Reward shaping tuned for aggressive melee learning.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import socket
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn


ACTIONS = (
    "idle",
    "approach",
    "strafe_left",
    "strafe_right",
    "retreat",
    "attack",
    "approach_attack",
    "left_attack",
    "right_attack",
    "retreat_attack",
    "hold_range",
    "circle_left",
    "circle_right",
)
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTIONS)}
ATTACK_ACTIONS = {
    ACTION_TO_INDEX["attack"],
    ACTION_TO_INDEX["approach_attack"],
    ACTION_TO_INDEX["left_attack"],
    ACTION_TO_INDEX["right_attack"],
    ACTION_TO_INDEX["retreat_attack"],
}
RETREAT_ACTIONS = {
    ACTION_TO_INDEX["retreat"],
    ACTION_TO_INDEX["retreat_attack"],
}
APPROACH_ACTIONS = {
    ACTION_TO_INDEX["approach"],
    ACTION_TO_INDEX["approach_attack"],
}

ENEMY_SLOTS = 3
BASE_STATE_SIZE = 35
MELEE_STATE_SIZE = 39
RANGED_STATE_SIZE = 39
RANGED_MIN_DISTANCE = 5.0
RANGED_MAX_DISTANCE = 11.0


class Transition(NamedTuple):
    state_sequence: list[list[float]]
    action: int
    reward: float
    next_state_sequence: list[list[float]]
    done: bool
    discount: float


class RawStep(NamedTuple):
    state_sequence: list[list[float]]
    action: int
    reward: float
    next_state_sequence: list[list[float]]
    done: bool


@dataclass
class RewardInfo:
    total: float
    distance: float = 0.0
    damage: float = 0.0
    injury: float = 0.0
    kill: float = 0.0
    terminal: float = 0.0
    attack: float = 0.0
    facing: float = 0.0
    time: float = 0.0


@dataclass
class CombatMemory:
    steps_since_attack: int = 100
    steps_since_damage: int = 100
    steps_since_injury: int = 100
    retreat_without_damage: int = 0
    approach_credit: float = 0.0
    stale_steps: int = 0

    def reset(self) -> None:
        self.steps_since_attack = 100
        self.steps_since_damage = 100
        self.steps_since_injury = 100
        self.retreat_without_damage = 0
        self.approach_credit = 0.0
        self.stale_steps = 0


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    enemy_limit: int
    enemy_health_scale: float
    enemy_distance: float
    advance_win_rate: float


class Curriculum:
    STAGES = (
        CurriculumStage("warmup", 0, 0.35, 0.0, 0.70),
        CurriculumStage("easy", 0, 0.55, 0.0, 0.70),
        CurriculumStage("normal", 0, 0.80, 0.0, 0.70),
        CurriculumStage("hard", 0, 1.0, 0.0, 0.70),
        CurriculumStage("elite", 0, 1.20, 0.0, 1.01),
    )

    def __init__(self, index: int = 0) -> None:
        self.index = min(max(index, 0), len(self.STAGES) - 1)

    @property
    def current(self) -> CurriculumStage:
        return self.STAGES[self.index]

    def maybe_advance(self, eval_win_rate: float) -> bool:
        if self.index >= len(self.STAGES) - 1:
            return False
        if eval_win_rate < self.current.advance_win_rate:
            return False
        self.index += 1
        return True


class NStepAccumulator:
    def __init__(self, steps: int, gamma: float) -> None:
        self.steps = steps
        self.gamma = gamma
        self._items: deque[RawStep] = deque()

    def append(self, item: RawStep) -> list[Transition]:
        self._items.append(item)
        transitions: list[Transition] = []
        if len(self._items) >= self.steps:
            transitions.append(self._build_transition())
            self._items.popleft()
        if item.done:
            while self._items:
                transitions.append(self._build_transition())
                self._items.popleft()
        return transitions

    def clear(self) -> None:
        self._items.clear()

    def _build_transition(self) -> Transition:
        reward = 0.0
        last = self._items[0]
        used_steps = 0
        for used_steps, item in enumerate(self._items, start=1):
            reward += (self.gamma ** (used_steps - 1)) * item.reward
            last = item
            if item.done or used_steps >= self.steps:
                break
        first = self._items[0]
        return Transition(
            state_sequence=first.state_sequence,
            action=first.action,
            reward=reward,
            next_state_sequence=last.next_state_sequence,
            done=last.done,
            discount=self.gamma ** used_steps,
        )


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self._items: list[Transition] = []
        self._priorities = np.zeros(capacity, dtype=np.float32)
        self._next_index = 0

    def append(self, transition: Transition, priority: float | None = None) -> None:
        if priority is None:
            priority = float(self._priorities[: len(self._items)].max(initial=1.0))
        if len(self._items) < self.capacity:
            self._items.append(transition)
        else:
            self._items[self._next_index] = transition
        self._priorities[self._next_index] = max(float(priority), 1e-5)
        self._next_index = (self._next_index + 1) % self.capacity

    def sample(
        self, size: int, beta: float, device: torch.device
    ) -> tuple[list[Transition], np.ndarray, torch.Tensor]:
        priorities = self._priorities[: len(self._items)]
        probabilities = priorities ** self.alpha
        probability_sum = probabilities.sum()
        if probability_sum <= 0.0:
            probabilities = np.ones_like(probabilities) / len(probabilities)
        else:
            probabilities /= probability_sum
        indexes = np.random.choice(len(self._items), size=size, p=probabilities)
        weights = (len(self._items) * probabilities[indexes]) ** (-beta)
        weights /= max(weights.max(), 1e-8)
        return (
            [self._items[index] for index in indexes],
            indexes,
            torch.tensor(weights, dtype=torch.float32, device=device),
        )

    def update_priorities(self, indexes: np.ndarray, errors: torch.Tensor) -> None:
        priorities = errors.detach().abs().cpu().numpy() + 1e-5
        for index, priority in zip(indexes, priorities):
            self._priorities[index] = float(priority)

    def clear(self) -> None:
        self._items.clear()
        self._priorities.fill(0.0)
        self._next_index = 0

    def __len__(self) -> int:
        return len(self._items)


class RecurrentDuelingDqn(nn.Module):
    def __init__(self, state_size: int = BASE_STATE_SIZE, hidden_size: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.memory = nn.GRU(256, hidden_size, batch_first=True)
        self.value = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, len(ACTIONS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(1)
        batch_size, sequence_length, state_size = inputs.shape
        encoded = self.encoder(inputs.reshape(batch_size * sequence_length, state_size))
        encoded = encoded.reshape(batch_size, sequence_length, -1)
        memory_output, _hidden = self.memory(encoded)
        features = memory_output[:, -1, :]
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class UnityCommandController:
    def __init__(self, host: str, port: int, enabled: bool) -> None:
        self.enabled = enabled
        self._endpoint = (host, port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sequence = 0

    def apply(self, action: int, time_scale: float) -> None:
        self._send(action=action, restart=False, stage=None, time_scale=time_scale)

    def restart(
        self, curriculum_index: int, stage: CurriculumStage, time_scale: float
    ) -> None:
        self._send(
            action=0,
            restart=True,
            stage=(curriculum_index, stage),
            time_scale=time_scale,
        )

    def _send(
        self,
        action: int,
        restart: bool,
        stage: tuple[int, CurriculumStage] | None,
        time_scale: float,
    ) -> None:
        if not self.enabled:
            return
        self._sequence += 1
        packet: dict[str, Any] = {
            "sequence": self._sequence,
            "action": action,
            "restart": restart,
            "time_scale": time_scale,
        }
        if stage is not None:
            curriculum_index, values = stage
            packet.update(
                {
                    "curriculum_stage": curriculum_index,
                    "enemy_limit": values.enemy_limit,
                    "enemy_health_scale": values.enemy_health_scale,
                    "enemy_distance": values.enemy_distance,
                }
            )
        payload = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        self._socket.sendto(payload, self._endpoint)

    def close(self) -> None:
        self.apply(0, 1.0)
        self._socket.close()


class Metrics:
    def __init__(self, path: Path) -> None:
        self.started_at = time.monotonic()
        self.last_report_at = self.started_at
        self.last_report_step = 0
        self.losses: deque[float] = deque(maxlen=100)
        self.episode_rewards: deque[float] = deque(maxlen=20)
        self.action_counts: Counter[str] = Counter()
        self.wins = 0
        self.deaths = 0
        self.path = path
        self._header_written = path.exists() and path.stat().st_size > 0

    def record_episode(self, reward: float, won: bool, died: bool) -> None:
        self.episode_rewards.append(reward)
        self.wins += int(won)
        self.deaths += int(died)

    def report(
        self,
        step: int,
        episode: int,
        packet: dict[str, Any],
        action: int,
        epsilon: float,
        beta: float,
        replay_size: int,
        episode_reward: float,
        interval: float,
        stage: CurriculumStage,
        evaluating: bool,
        best_eval_win_rate: float,
    ) -> None:
        now = time.monotonic()
        if now - self.last_report_at < interval:
            return
        period_steps = step - self.last_report_step
        period_seconds = max(now - self.last_report_at, 0.001)
        total_seconds = max(now - self.started_at, 0.001)
        current_distance = distance(packet)
        hp = player_health_ratio(packet) * 100.0
        enemy_hp = enemy_health_ratio(packet) * 100.0
        loss = average(self.losses)
        avg_reward = average(self.episode_rewards)
        mode = "EVAL" if evaluating else "TRAIN"
        print(
            f"[{mode}] step={step} ep={episode} stage={stage.name} "
            f"SPS={period_steps / period_seconds:.1f} totalSPS={step / total_seconds:.1f} "
            f"eps={epsilon:.2f} beta={beta:.2f} replay={replay_size} "
            f"loss={loss:.4f} best={best_eval_win_rate:.0%}",
            flush=True,
        )
        print(
            f"       action={ACTIONS[action]} dist={format_optional(current_distance)} "
            f"HP={hp:.0f}% enemyHP={enemy_hp:.0f}% enemies={int(packet.get('enemy_count', 0))} "
            f"reward={episode_reward:.2f} avg20={avg_reward:.2f} W/D={self.wins}/{self.deaths} "
            f"top={self.action_counts.most_common(4)}",
            flush=True,
        )
        self._write_csv(
            {
                "step": step,
                "episode": episode,
                "mode": mode.lower(),
                "stage": stage.name,
                "sps": round(period_steps / period_seconds, 3),
                "epsilon": round(epsilon, 5),
                "beta": round(beta, 5),
                "replay": replay_size,
                "loss": round(loss, 6),
                "distance": "" if current_distance is None else round(current_distance, 4),
                "player_hp_percent": round(hp, 2),
                "enemy_hp_percent": round(enemy_hp, 2),
                "enemies": int(packet.get("enemy_count", 0)),
                "episode_reward": round(episode_reward, 4),
                "avg_reward_20": round(avg_reward, 4),
                "wins": self.wins,
                "deaths": self.deaths,
                "best_eval_win_rate": round(best_eval_win_rate, 4),
                "action": ACTIONS[action],
            }
        )
        self.last_report_at = now
        self.last_report_step = step

    def _write_csv(self, row: dict[str, Any]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def average(values: deque[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def format_optional(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def ratio(value: float, maximum: float) -> float:
    return clamp(value / maximum, 0.0, 1.0) if maximum > 0.0 else 0.0


def player_health_ratio(packet: dict[str, Any]) -> float:
    return ratio(
        float(packet.get("player_health", 0.0)),
        float(packet.get("player_max_health", 0.0)),
    )


def enemy_health_ratio(packet: dict[str, Any]) -> float:
    return ratio(
        float(packet.get("enemy_health", 0.0)),
        float(packet.get("enemy_max_health", 0.0)),
    )


def distance(packet: dict[str, Any]) -> float | None:
    if not packet.get("has_enemy"):
        return None
    if "enemy_distance" in packet:
        return float(packet["enemy_distance"])
    return math.dist(
        (packet["player_x"], packet["player_y"], packet["player_z"]),
        (packet["enemy_x"], packet["enemy_y"], packet["enemy_z"]),
    )


def state_size_for_profile(profile: str) -> int:
    if profile == "melee":
        return MELEE_STATE_SIZE
    if profile == "ranged":
        return RANGED_STATE_SIZE
    return BASE_STATE_SIZE


def is_terminal(packet: dict[str, Any]) -> bool:
    return bool(packet.get("player_dead")) or int(packet.get("enemy_count", 0)) <= 0


def packet_enemies(packet: dict[str, Any]) -> list[dict[str, Any]]:
    enemies = packet.get("enemies")
    if isinstance(enemies, list) and enemies:
        return [enemy for enemy in enemies if isinstance(enemy, dict)]
    if not packet.get("has_enemy"):
        return []
    return [
        {
            "x": packet.get("enemy_x", 0.0),
            "y": packet.get("enemy_y", 0.0),
            "z": packet.get("enemy_z", 0.0),
            "health": packet.get("enemy_health", 0.0),
            "max_health": packet.get("enemy_max_health", 0.0),
            "velocity_x": packet.get("enemy_velocity_x", 0.0),
            "velocity_y": packet.get("enemy_velocity_y", 0.0),
            "velocity_z": packet.get("enemy_velocity_z", 0.0),
        }
    ]


def local_axes(packet: dict[str, Any]) -> tuple[float, float, float, float]:
    forward_x = float(packet.get("player_forward_x", 0.0))
    forward_z = float(packet.get("player_forward_z", 1.0))
    forward_length = max(math.sqrt(forward_x * forward_x + forward_z * forward_z), 0.001)
    forward_x /= forward_length
    forward_z /= forward_length
    right_x, right_z = forward_z, -forward_x
    return forward_x, forward_z, right_x, right_z


def facing_to_enemy(packet: dict[str, Any]) -> float:
    if not packet.get("has_enemy"):
        return 0.0
    if "enemy_forward_dot" in packet:
        return clamp(float(packet.get("enemy_forward_dot", 0.0)), -1.0, 1.0)
    dx = float(packet.get("enemy_x", 0.0)) - float(packet.get("player_x", 0.0))
    dz = float(packet.get("enemy_z", 0.0)) - float(packet.get("player_z", 0.0))
    planar_distance = max(math.sqrt(dx * dx + dz * dz), 0.001)
    forward_x, forward_z, _right_x, _right_z = local_axes(packet)
    return clamp((dx * forward_x + dz * forward_z) / planar_distance, -1.0, 1.0)


def side_to_enemy(packet: dict[str, Any]) -> float:
    if not packet.get("has_enemy"):
        return 0.0
    if "enemy_side_dot" in packet:
        return clamp(float(packet.get("enemy_side_dot", 0.0)), -1.0, 1.0)
    dx = float(packet.get("enemy_x", 0.0)) - float(packet.get("player_x", 0.0))
    dz = float(packet.get("enemy_z", 0.0)) - float(packet.get("player_z", 0.0))
    planar_distance = max(math.sqrt(dx * dx + dz * dz), 0.001)
    _forward_x, _forward_z, right_x, right_z = local_axes(packet)
    return clamp((dx * right_x + dz * right_z) / planar_distance, -1.0, 1.0)


def state_from_packet(
    packet: dict[str, Any], profile: str = "generic", memory: CombatMemory | None = None
) -> list[float]:
    state_size = state_size_for_profile(profile)
    if not packet.get("has_enemy"):
        return [0.0] * state_size

    memory = memory or CombatMemory()
    forward_x, forward_z, right_x, right_z = local_axes(packet)
    player_x = float(packet.get("player_x", 0.0))
    player_y = float(packet.get("player_y", 0.0))
    player_z = float(packet.get("player_z", 0.0))
    enemy_x = float(packet.get("enemy_x", 0.0))
    enemy_y = float(packet.get("enemy_y", 0.0))
    enemy_z = float(packet.get("enemy_z", 0.0))
    dx = enemy_x - player_x
    dy = enemy_y - player_y
    dz = enemy_z - player_z
    current_distance = max(math.sqrt(dx * dx + dy * dy + dz * dz), 0.001)
    player_vx = float(packet.get("player_velocity_x", 0.0))
    player_vy = float(packet.get("player_velocity_y", 0.0))
    player_vz = float(packet.get("player_velocity_z", 0.0))
    relative_vx = float(packet.get("enemy_velocity_x", 0.0)) - player_vx
    relative_vy = float(packet.get("enemy_velocity_y", 0.0)) - player_vy
    relative_vz = float(packet.get("enemy_velocity_z", 0.0)) - player_vz
    ahead = clamp((dx * forward_x + dz * forward_z) / current_distance, -1.0, 1.0)
    side = clamp((dx * right_x + dz * right_z) / current_distance, -1.0, 1.0)
    grounded = bool(packet.get("player_grounded"))

    state = [
        side,
        clamp(dy / current_distance, -1.0, 1.0),
        ahead,
        clamp(current_distance / 50.0, 0.0, 2.0),
        player_health_ratio(packet),
        enemy_health_ratio(packet),
        clamp(float(packet.get("enemy_count", 0)) / 10.0, 0.0, 1.0),
        clamp((player_vx * right_x + player_vz * right_z) / 10.0, -2.0, 2.0),
        clamp(player_vy / 10.0, -2.0, 2.0),
        clamp((player_vx * forward_x + player_vz * forward_z) / 10.0, -2.0, 2.0),
        clamp((relative_vx * right_x + relative_vz * right_z) / 10.0, -2.0, 2.0),
        clamp(relative_vy / 10.0, -2.0, 2.0),
        clamp((relative_vx * forward_x + relative_vz * forward_z) / 10.0, -2.0, 2.0),
        1.0 if grounded else 0.0,
        clamp(float(packet.get("time_scale", 1.0)) / 4.0, 0.0, 3.0),
    ]

    enemies = packet_enemies(packet)
    enemies.sort(
        key=lambda enemy: (
            float(enemy.get("x", 0.0)) - player_x
        )
        ** 2
        + (float(enemy.get("y", 0.0)) - player_y) ** 2
        + (float(enemy.get("z", 0.0)) - player_z) ** 2
    )
    for index in range(ENEMY_SLOTS):
        if index >= len(enemies):
            state.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        enemy = enemies[index]
        ex = float(enemy.get("x", 0.0))
        ey = float(enemy.get("y", 0.0))
        ez = float(enemy.get("z", 0.0))
        evx = float(enemy.get("velocity_x", 0.0))
        evz = float(enemy.get("velocity_z", 0.0))
        edx = ex - player_x
        edy = ey - player_y
        edz = ez - player_z
        edist = max(math.sqrt(edx * edx + edy * edy + edz * edz), 0.001)
        planar = max(math.sqrt(edx * edx + edz * edz), 0.001)
        direction_x = edx / planar
        direction_z = edz / planar
        closing_speed = -((evx - player_vx) * direction_x + (evz - player_vz) * direction_z)
        state.extend(
            [
                clamp((edx * right_x + edz * right_z) / edist, -1.0, 1.0),
                clamp((edx * forward_x + edz * forward_z) / edist, -1.0, 1.0),
                clamp(edist / 30.0, 0.0, 2.0),
                ratio(float(enemy.get("health", 0.0)), float(enemy.get("max_health", 0.0))),
                clamp(closing_speed / 10.0, -1.0, 1.0),
            ]
        )

    attack_ready = packet.get("attack_ready")
    if attack_ready is None:
        attack_ready = memory.steps_since_attack > 8
    last_attack_age = float(
        packet.get("last_attack_age", min(memory.steps_since_attack * 0.08, 2.0))
    )
    state.extend(
        [
            clamp(ahead, -1.0, 1.0),
            clamp(abs(side), 0.0, 1.0),
            1.0 if attack_ready else 0.0,
            clamp(last_attack_age / 2.0, 0.0, 1.0),
            1.0 if (not grounded and player_vy < -0.5) else 0.0,
        ]
    )

    if profile in {"melee", "ranged"}:
        state.extend(
            [
                clamp(memory.steps_since_attack / 30.0, 0.0, 1.0),
                clamp(memory.steps_since_damage / 30.0, 0.0, 1.0),
                clamp(memory.steps_since_injury / 30.0, 0.0, 1.0),
                clamp(memory.retreat_without_damage / 30.0, 0.0, 1.0),
            ]
        )
    if len(state) != state_size:
        raise RuntimeError(f"state size mismatch: got {len(state)}, expected {state_size}")
    return state


def make_state_sequence(
    history: deque[list[float]], current_state: list[float], memory_steps: int
) -> list[list[float]]:
    memory_steps = max(memory_steps, 1)
    sequence = list(history)[-(memory_steps - 1) :] + [current_state]
    if len(sequence) < memory_steps:
        pad = sequence[0] if sequence else current_state
        sequence = [pad] * (memory_steps - len(sequence)) + sequence
    return sequence


def reward_between(
    previous: dict[str, Any],
    current: dict[str, Any],
    previous_action: int | None = None,
    profile: str = "generic",
    memory: CombatMemory | None = None,
) -> RewardInfo:
    if profile == "ranged":
        return ranged_reward_between(
            previous, current, previous_action or 0, memory or CombatMemory()
        )
    return melee_reward_between(
        previous, current, previous_action or 0, memory or CombatMemory()
    )


def melee_reward_between(
    previous: dict[str, Any],
    current: dict[str, Any],
    previous_action: int,
    memory: CombatMemory,
) -> RewardInfo:
    info = RewardInfo(total=-0.012, time=-0.012)
    old_distance = distance(previous)
    new_distance = distance(current)
    same_enemy = int(previous.get("enemy_runtime_index", -1)) == int(
        current.get("enemy_runtime_index", -2)
    )
    damage_delta = (
        max(enemy_health_ratio(previous) - enemy_health_ratio(current), 0.0)
        if same_enemy
        else 0.0
    )
    injury_delta = max(player_health_ratio(previous) - player_health_ratio(current), 0.0)
    previous_steps_since_attack = memory.steps_since_attack
    memory.steps_since_attack = min(memory.steps_since_attack + 1, 100)
    memory.steps_since_damage = min(memory.steps_since_damage + 1, 100)
    memory.steps_since_injury = min(memory.steps_since_injury + 1, 100)
    memory.stale_steps = min(memory.stale_steps + 1, 200)
    if previous_action in ATTACK_ACTIONS:
        memory.steps_since_attack = 0

    if old_distance is not None and new_distance is not None:
        approach = clamp(old_distance - new_distance, -2.0, 2.0)
        facing = facing_to_enemy(current)
        if approach > 0.01 and new_distance > 1.35:
            info.distance += min(0.10, approach * 0.12)
            memory.approach_credit = min(memory.approach_credit + approach * 0.25, 2.0)
        elif approach < -0.02 and previous_action in RETREAT_ACTIONS:
            memory.retreat_without_damage += 1
            if memory.steps_since_injury > 12:
                info.distance -= min(0.08 + memory.retreat_without_damage * 0.006, 0.22)
        else:
            memory.retreat_without_damage = max(memory.retreat_without_damage - 2, 0)
            memory.approach_credit *= 0.985

        if previous_action == ACTION_TO_INDEX["idle"] and new_distance > 2.0:
            info.distance -= 0.025
        if previous_action in APPROACH_ACTIONS and new_distance < 0.95:
            info.distance -= 0.035
        if new_distance < 4.0 and facing > 0.72:
            info.facing += 0.018
        if new_distance < 3.0 and facing < 0.20:
            info.facing -= 0.035
        if previous_action in ATTACK_ACTIONS:
            if new_distance > 2.8:
                info.attack -= 0.09
            elif facing < 0.40:
                info.attack -= 0.06
            elif 0.9 <= new_distance <= 2.4:
                info.attack += 0.025
            if previous_steps_since_attack < 5:
                info.attack -= 0.04

    if damage_delta > 0.0:
        info.damage = damage_delta * 42.0 + 1.2 + memory.approach_credit
        if previous_action in ATTACK_ACTIONS:
            info.damage += 0.9
        memory.steps_since_damage = 0
        memory.retreat_without_damage = 0
        memory.approach_credit = 0.0
        memory.stale_steps = 0
    elif memory.stale_steps > 70 and new_distance is not None and new_distance > 2.5:
        info.time -= 0.025

    if injury_delta > 0.0:
        info.injury = -injury_delta * 24.0
        memory.steps_since_injury = 0
        if previous_action in RETREAT_ACTIONS:
            info.injury -= 0.05

    old_enemy_count = int(previous.get("enemy_count", 0))
    new_enemy_count = int(current.get("enemy_count", 0))
    if new_enemy_count < old_enemy_count:
        info.kill = 36.0 * (old_enemy_count - new_enemy_count)
    if new_enemy_count <= 0 < old_enemy_count:
        info.terminal += 80.0
    if current.get("player_dead") and not previous.get("player_dead"):
        info.terminal -= 55.0

    info.total += (
        info.distance
        + info.damage
        + info.injury
        + info.kill
        + info.terminal
        + info.attack
        + info.facing
    )
    return info


def ranged_reward_between(
    previous: dict[str, Any],
    current: dict[str, Any],
    previous_action: int,
    memory: CombatMemory,
) -> RewardInfo:
    info = RewardInfo(total=-0.010, time=-0.010)
    old_distance = distance(previous)
    new_distance = distance(current)
    same_enemy = int(previous.get("enemy_runtime_index", -1)) == int(
        current.get("enemy_runtime_index", -2)
    )
    damage_delta = (
        max(enemy_health_ratio(previous) - enemy_health_ratio(current), 0.0)
        if same_enemy
        else 0.0
    )
    injury_delta = max(player_health_ratio(previous) - player_health_ratio(current), 0.0)
    previous_steps_since_attack = memory.steps_since_attack
    memory.steps_since_attack = min(memory.steps_since_attack + 1, 100)
    memory.steps_since_damage = min(memory.steps_since_damage + 1, 100)
    memory.steps_since_injury = min(memory.steps_since_injury + 1, 100)
    if previous_action in ATTACK_ACTIONS:
        memory.steps_since_attack = 0
        if previous_steps_since_attack < 8:
            info.attack -= 0.025

    if old_distance is not None and new_distance is not None:
        movement = clamp(new_distance - old_distance, -2.0, 2.0)
        facing = facing_to_enemy(current)
        if new_distance < RANGED_MIN_DISTANCE:
            info.distance += movement * 0.16
        elif new_distance > RANGED_MAX_DISTANCE:
            info.distance -= movement * 0.10
        else:
            info.distance += 0.015
        if facing > 0.75:
            info.facing += 0.018
        if previous_action in ATTACK_ACTIONS and facing < 0.45:
            info.attack -= 0.05

    if damage_delta > 0.0:
        range_bonus = 0.8 if new_distance is not None and new_distance >= RANGED_MIN_DISTANCE else 0.0
        info.damage = damage_delta * 36.0 + 1.0 + range_bonus
        memory.steps_since_damage = 0
        memory.retreat_without_damage = 0
    if injury_delta > 0.0:
        info.injury = -injury_delta * 22.0
        memory.steps_since_injury = 0

    old_enemy_count = int(previous.get("enemy_count", 0))
    new_enemy_count = int(current.get("enemy_count", 0))
    if new_enemy_count < old_enemy_count:
        info.kill = 34.0 * (old_enemy_count - new_enemy_count)
    if new_enemy_count <= 0 < old_enemy_count:
        info.terminal += 75.0
    if current.get("player_dead") and not previous.get("player_dead"):
        info.terminal -= 55.0

    info.total += (
        info.distance
        + info.damage
        + info.injury
        + info.kill
        + info.terminal
        + info.attack
        + info.facing
    )
    return info


def linear_schedule(step: int, start: float, end: float, decay_steps: int) -> float:
    progress = min(step / max(decay_steps, 1), 1.0)
    return start + (end - start) * progress


def choose_action(
    model: RecurrentDuelingDqn,
    state_sequence: list[list[float]],
    epsilon: float,
    device: torch.device,
) -> int:
    if random.random() < epsilon:
        return random.randrange(len(ACTIONS))
    model.eval()
    with torch.no_grad():
        values = model(torch.tensor([state_sequence], dtype=torch.float32, device=device))
    model.train()
    return int(values.argmax(dim=1).item())


def train_batch(
    model: RecurrentDuelingDqn,
    target: RecurrentDuelingDqn,
    optimizer: torch.optim.Optimizer,
    replay: PrioritizedReplayBuffer,
    batch_size: int,
    beta: float,
    device: torch.device,
) -> float | None:
    if len(replay) < batch_size:
        return None
    batch, indexes, weights = replay.sample(batch_size, beta, device)
    states = torch.tensor(
        [item.state_sequence for item in batch], dtype=torch.float32, device=device
    )
    actions = torch.tensor(
        [item.action for item in batch], dtype=torch.int64, device=device
    ).unsqueeze(1)
    rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32, device=device)
    next_states = torch.tensor(
        [item.next_state_sequence for item in batch], dtype=torch.float32, device=device
    )
    done = torch.tensor([item.done for item in batch], dtype=torch.float32, device=device)
    discounts = torch.tensor(
        [item.discount for item in batch], dtype=torch.float32, device=device
    )

    predicted = model(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        next_actions = model(next_states).argmax(dim=1, keepdim=True)
        next_values = target(next_states).gather(1, next_actions).squeeze(1)
        expected = rewards + discounts * next_values * (1.0 - done)
    errors = expected - predicted
    losses = nn.functional.smooth_l1_loss(predicted, expected, reduction="none")
    loss = (weights * losses).mean()

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    replay.update_priorities(indexes, errors)
    return float(loss.item())


def optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def save_checkpoint(
    path: Path,
    model: RecurrentDuelingDqn,
    optimizer: torch.optim.Optimizer,
    step: int,
    curriculum_index: int,
    best_eval_win_rate: float,
    profile: str = "generic",
    memory_steps: int = 8,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "curriculum_index": curriculum_index,
            "best_eval_win_rate": best_eval_win_rate,
            "profile": profile,
            "memory_steps": memory_steps,
            "actions": ACTIONS,
            "state_size": state_size_for_profile(profile),
            "architecture": "recurrent_macro_dqn_v1",
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: RecurrentDuelingDqn,
    optimizer: torch.optim.Optimizer,
    expected_profile: str,
    expected_memory_steps: int,
    device: torch.device,
) -> tuple[int, int, float]:
    if not path.exists():
        return 0, 0, 0.0
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if str(checkpoint.get("profile", expected_profile)) != expected_profile:
        raise SystemExit(f"Checkpoint profile mismatch: {path}")
    if checkpoint.get("architecture") != "recurrent_macro_dqn_v1":
        raise SystemExit(
            f"Old checkpoint architecture. Keep it, but use a new model file: {path}"
        )
    checkpoint_memory_steps = int(checkpoint.get("memory_steps", expected_memory_steps))
    if checkpoint_memory_steps != expected_memory_steps:
        raise SystemExit(
            f"Checkpoint memory_steps={checkpoint_memory_steps}, "
            f"expected {expected_memory_steps}: {path}"
        )
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    optimizer_to_device(optimizer, device)
    return (
        int(checkpoint.get("step", 0)),
        int(checkpoint.get("curriculum_index", 0)),
        float(checkpoint.get("best_eval_win_rate", 0.0)),
    )


def restore_policy(
    path: Path,
    model: RecurrentDuelingDqn,
    target: RecurrentDuelingDqn,
    optimizer: torch.optim.Optimizer,
    expected_profile: str,
    expected_memory_steps: int,
    device: torch.device,
) -> bool:
    if not path.exists():
        return False
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if str(checkpoint.get("profile", expected_profile)) != expected_profile:
        return False
    if checkpoint.get("architecture") != "recurrent_macro_dqn_v1":
        return False
    if int(checkpoint.get("memory_steps", expected_memory_steps)) != expected_memory_steps:
        return False
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    optimizer_to_device(optimizer, device)
    target.load_state_dict(model.state_dict())
    return True


def load_demo_samples(
    path: Path, profile: str, memory_steps: int, state_size: int
) -> list[tuple[list[list[float]], int]]:
    if not path.exists():
        return []
    samples: list[tuple[list[list[float]], int]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("profile", profile) != profile:
                continue
            action = int(row.get("action", -1))
            if action < 0 or action >= len(ACTIONS):
                continue
            sequence = row.get("state_sequence")
            if not isinstance(sequence, list):
                state = row.get("state")
                if not isinstance(state, list):
                    continue
                sequence = [state] * memory_steps
            if len(sequence) != memory_steps:
                if not sequence:
                    continue
                sequence = [sequence[0]] * max(0, memory_steps - len(sequence)) + sequence
                sequence = sequence[-memory_steps:]
            if any(not isinstance(state, list) or len(state) != state_size for state in sequence):
                continue
            samples.append((sequence, action))
    return samples


def pretrain_from_demos(
    model: RecurrentDuelingDqn,
    optimizer: torch.optim.Optimizer,
    samples: list[tuple[list[list[float]], int]],
    steps: int,
    batch_size: int,
    device: torch.device,
) -> None:
    if not samples or steps <= 0:
        return
    print(
        f"[DEMO] supervised pretrain: samples={len(samples)} steps={steps}",
        flush=True,
    )
    model.train()
    for step in range(1, steps + 1):
        batch = random.choices(samples, k=min(batch_size, len(samples)))
        states = torch.tensor([item[0] for item in batch], dtype=torch.float32, device=device)
        actions = torch.tensor([item[1] for item in batch], dtype=torch.int64, device=device)
        logits = model(states)
        loss = nn.functional.cross_entropy(logits, actions)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[DEMO] step={step}/{steps} loss={loss.item():.4f}", flush=True)


def record_demo(args: argparse.Namespace) -> None:
    memory = CombatMemory()
    history: deque[list[float]] = deque(maxlen=max(args.memory_steps - 1, 0))
    previous_packet: dict[str, Any] | None = None
    previous_action: int | None = None
    episode_rows: list[dict[str, Any]] = []
    episode_index = 1
    kept_episodes = 0
    dropped_episodes = 0
    output = args.record_demo
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    print(
        f"[DEMO] recording to {output}. Toggle plugin recording with R in TABS. "
        f"wins_only={args.record_wins_only}",
        flush=True,
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_socket:
        udp_socket.bind((args.host, args.telemetry_port))
        with output.open("a", encoding="utf-8") as file:
            while True:
                raw_packet, _sender = udp_socket.recvfrom(65535)
                try:
                    packet = json.loads(raw_packet.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                terminal = is_terminal(packet)
                if previous_packet is not None and previous_action is not None:
                    reward_between(previous_packet, packet, previous_action, args.profile, memory)
                if terminal or not packet.get("has_enemy"):
                    if episode_rows:
                        won = (
                            terminal
                            and int(packet.get("enemy_count", 0)) <= 0
                            and not bool(packet.get("player_dead"))
                        )
                        if won or not args.record_wins_only:
                            for row in episode_rows:
                                row["episode"] = episode_index
                                row["won"] = won
                                file.write(json.dumps(row, separators=(",", ":")) + "\n")
                            file.flush()
                            count += len(episode_rows)
                            kept_episodes += 1
                            print(
                                f"[DEMO] kept episode={episode_index} won={won} "
                                f"rows={len(episode_rows)} total_samples={count}",
                                flush=True,
                            )
                        else:
                            dropped_episodes += 1
                            print(
                                f"[DEMO] dropped loss episode={episode_index} "
                                f"rows={len(episode_rows)} kept={kept_episodes} dropped={dropped_episodes}",
                                flush=True,
                            )
                        episode_index += 1
                        episode_rows.clear()
                    history.clear()
                    memory.reset()
                    previous_packet = packet
                    previous_action = None
                    continue
                if args.record_only_when_toggled and packet.get("demo_recording") is False:
                    if episode_rows:
                        dropped_episodes += 1
                        print(
                            f"[DEMO] dropped unfinished episode={episode_index} "
                            f"rows={len(episode_rows)} because R recording is OFF",
                            flush=True,
                        )
                        episode_index += 1
                        episode_rows.clear()
                    previous_packet = packet
                    previous_action = None
                    continue
                action = int(packet.get("human_action", -1))
                if action < 0 or action >= len(ACTIONS):
                    previous_packet = packet
                    previous_action = None
                    continue
                state = state_from_packet(packet, args.profile, memory)
                sequence = make_state_sequence(history, state, args.memory_steps)
                row = {
                    "profile": args.profile,
                    "state_sequence": sequence,
                    "state": state,
                    "action": action,
                    "action_name": ACTIONS[action],
                    "done": terminal,
                    "distance": distance(packet),
                    "player_hp": player_health_ratio(packet),
                    "enemy_hp": enemy_health_ratio(packet),
                    "time": time.time(),
                }
                episode_rows.append(row)
                if len(episode_rows) % 100 == 0:
                    print(
                        f"[DEMO] current_episode_rows={len(episode_rows)} "
                        f"saved_samples={count}",
                        flush=True,
                    )
                history.append(state)
                previous_packet = packet
                previous_action = action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--telemetry-port", type=int, default=5000)
    parser.add_argument("--command-port", type=int, default=5001)
    parser.add_argument("--model", type=Path, default=Path("tabs_melee_skill_gpu.pt"))
    parser.add_argument(
        "--best-model", type=Path, default=Path("tabs_melee_skill_gpu_best.pt")
    )
    parser.add_argument("--metrics", type=Path, default=Path("training_metrics_skill.csv"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument(
        "--profile", choices=("generic", "melee", "ranged"), default="melee"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--memory-steps", type=int, default=8)
    parser.add_argument("--record-demo", type=Path)
    parser.add_argument("--record-only-when-toggled", action="store_true", default=True)
    parser.add_argument("--record-wins-only", action="store_true", default=True)
    parser.add_argument("--record-all-outcomes", dest="record_wins_only", action="store_false")
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--demo-pretrain-steps", type=int, default=800)
    parser.add_argument("--force-demo-pretrain", action="store_true")
    parser.add_argument("--time-scale", type=float, default=4.0)
    parser.add_argument("--eval-time-scale", type=float, default=1.0)
    parser.add_argument("--action-interval", type=float, default=0.07)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-size", type=int, default=200_000)
    parser.add_argument("--gamma", type=float, default=0.97)
    parser.add_argument("--n-steps", type=int, default=3)
    parser.add_argument("--priority-alpha", type=float, default=0.5)
    parser.add_argument("--beta-start", type=float, default=0.4)
    parser.add_argument("--beta-decay-steps", type=int, default=100_000)
    parser.add_argument("--learning-rate", type=float, default=0.00025)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--resume-epsilon-start", type=float, default=0.70)
    parser.add_argument("--epsilon-end", type=float, default=0.10)
    parser.add_argument("--epsilon-decay-steps", type=int, default=200_000)
    parser.add_argument("--updates-per-step", type=int, default=4)
    parser.add_argument("--target-sync-steps", type=int, default=400)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--stats-interval", type=float, default=3.0)
    parser.add_argument("--eval-every-episodes", type=int, default=30)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--curriculum-passes", type=int, default=2)
    parser.add_argument("--rollback-on-degradation", action="store_true")
    parser.add_argument("--rollback-drop", type=float, default=0.34)
    parser.add_argument("--max-steps", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.record_demo is not None:
        record_demo(args)
        return

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but torch.cuda.is_available() is False")
    device = torch.device("cuda" if device_name == "cuda" else "cpu")
    torch.set_num_threads(4)
    state_size = state_size_for_profile(args.profile)
    model = RecurrentDuelingDqn(state_size).to(device)
    target = RecurrentDuelingDqn(state_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    resuming = args.model.exists()
    step, curriculum_index, best_eval_win_rate = load_checkpoint(
        args.model, model, optimizer, args.profile, args.memory_steps, device
    )

    if args.demo is not None and (not resuming or args.force_demo_pretrain):
        demo_samples = load_demo_samples(
            args.demo, args.profile, args.memory_steps, state_size
        )
        pretrain_from_demos(
            model,
            optimizer,
            demo_samples,
            args.demo_pretrain_steps,
            args.batch_size,
            device,
        )

    exploration_step_offset = step if resuming else 0
    exploration_start = args.resume_epsilon_start if resuming else args.epsilon_start
    curriculum = Curriculum(curriculum_index)
    target.load_state_dict(model.state_dict())
    target.eval()
    replay = PrioritizedReplayBuffer(args.replay_size, args.priority_alpha)
    n_step = NStepAccumulator(args.n_steps, args.gamma)
    combat_memory = CombatMemory()
    state_history: deque[list[float]] = deque(maxlen=max(args.memory_steps - 1, 0))
    controller = UnityCommandController(args.host, args.command_port, not args.dry_run)
    metrics = Metrics(args.metrics)

    print(
        f"MACRO GRU trainer ready. device={device} model={args.model} "
        f"step={step} profile={args.profile} memory={args.memory_steps} "
        f"actions={len(ACTIONS)} curriculum={curriculum.current.name}",
        flush=True,
    )
    print(
        "Start TABS battle and possess your unit. Restart/possession after first fight is automatic.",
        flush=True,
    )

    previous_packet: dict[str, Any] | None = None
    previous_state_sequence: list[list[float]] | None = None
    previous_action: int | None = None
    episode_reward = 0.0
    episode = 1
    evaluating = args.eval
    eval_results: list[bool] = []
    curriculum_passes = 0
    train_episodes_since_eval = 0
    waiting_for_round = True
    last_action_time = 0.0

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_socket:
        udp_socket.bind((args.host, args.telemetry_port))
        try:
            while args.max_steps <= 0 or step < args.max_steps:
                raw_packet, _sender = udp_socket.recvfrom(65535)
                try:
                    packet = json.loads(raw_packet.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                terminal = is_terminal(packet)
                if waiting_for_round:
                    if terminal or not packet.get("has_enemy"):
                        continue
                    waiting_for_round = False
                    previous_packet = None
                    previous_state_sequence = None
                    previous_action = None
                    episode_reward = 0.0
                    n_step.clear()
                    combat_memory.reset()
                    state_history.clear()
                    mode = "EVAL" if evaluating else "TRAIN"
                    print(
                        f"[EPISODE] #{episode} start mode={mode} stage={curriculum.current.name}",
                        flush=True,
                    )

                now = time.monotonic()
                if not terminal and now - last_action_time < args.action_interval:
                    continue

                current_state = state_from_packet(packet, args.profile, combat_memory)
                current_state_sequence = make_state_sequence(
                    state_history, current_state, args.memory_steps
                )
                beta = linear_schedule(step, args.beta_start, 1.0, args.beta_decay_steps)

                if (
                    previous_packet is not None
                    and previous_state_sequence is not None
                    and previous_action is not None
                ):
                    reward = reward_between(
                        previous_packet,
                        packet,
                        previous_action,
                        args.profile,
                        combat_memory,
                    )
                    episode_reward += reward.total
                    training_enabled = not args.eval and not evaluating
                    if training_enabled:
                        raw_step = RawStep(
                            previous_state_sequence,
                            previous_action,
                            reward.total,
                            current_state_sequence,
                            terminal,
                        )
                        for transition in n_step.append(raw_step):
                            replay.append(transition)
                        loss = None
                        for _update in range(args.updates_per_step):
                            current_loss = train_batch(
                                model,
                                target,
                                optimizer,
                                replay,
                                args.batch_size,
                                beta,
                                device,
                            )
                            if current_loss is not None:
                                loss = current_loss
                                metrics.losses.append(current_loss)
                    if (
                        training_enabled
                        and step > 0
                        and step % args.target_sync_steps == 0
                    ):
                        target.load_state_dict(model.state_dict())
                    if (
                        training_enabled
                        and step > 0
                        and step % args.save_steps == 0
                    ):
                        save_checkpoint(
                            args.model,
                            model,
                            optimizer,
                            step,
                            curriculum.index,
                            best_eval_win_rate,
                            args.profile,
                            args.memory_steps,
                        )

                step += 1
                if terminal:
                    won = int(packet.get("enemy_count", 0)) <= 0
                    died = bool(packet.get("player_dead"))
                    metrics.record_episode(episode_reward, won, died)
                    print(
                        f"[EPISODE] #{episode} end reward={episode_reward:.2f} "
                        f"step={step} replay={len(replay)} win={won} death={died}",
                        flush=True,
                    )
                    if not args.eval and evaluating:
                        eval_results.append(won)
                        if len(eval_results) >= args.eval_episodes:
                            eval_win_rate = sum(eval_results) / len(eval_results)
                            if eval_win_rate > best_eval_win_rate:
                                best_eval_win_rate = eval_win_rate
                                save_checkpoint(
                                    args.best_model,
                                    model,
                                    optimizer,
                                    step,
                                    curriculum.index,
                                    best_eval_win_rate,
                                    args.profile,
                                    args.memory_steps,
                                )
                                print(
                                    f"[BEST] eval win rate={eval_win_rate:.0%}. saved={args.best_model}",
                                    flush=True,
                                )
                            if eval_win_rate >= curriculum.current.advance_win_rate:
                                curriculum_passes += 1
                            else:
                                curriculum_passes = 0
                            advanced = (
                                curriculum_passes >= args.curriculum_passes
                                and curriculum.maybe_advance(eval_win_rate)
                            )
                            if advanced:
                                curriculum_passes = 0
                                exploration_step_offset = step
                                exploration_start = args.resume_epsilon_start
                                print(
                                    f"[CURRICULUM] stage={curriculum.current.name}",
                                    flush=True,
                                )
                            if (
                                args.rollback_on_degradation
                                and eval_win_rate <= best_eval_win_rate - args.rollback_drop
                                and restore_policy(
                                    args.best_model,
                                    model,
                                    target,
                                    optimizer,
                                    args.profile,
                                    args.memory_steps,
                                    device,
                                )
                            ):
                                n_step.clear()
                                combat_memory.reset()
                                state_history.clear()
                                exploration_step_offset = step
                                exploration_start = args.resume_epsilon_start
                                print("[ROLLBACK] restored best policy; replay kept", flush=True)
                            print(
                                f"[EVAL] done win_rate={eval_win_rate:.0%} best={best_eval_win_rate:.0%}",
                                flush=True,
                            )
                            evaluating = False
                            eval_results.clear()
                            train_episodes_since_eval = 0
                    elif not args.eval:
                        train_episodes_since_eval += 1
                        if train_episodes_since_eval >= args.eval_every_episodes:
                            evaluating = True
                            eval_results.clear()
                            print(
                                f"[EVAL] next {args.eval_episodes} episodes no exploration",
                                flush=True,
                            )
                    if not args.eval:
                        save_checkpoint(
                            args.model,
                            model,
                            optimizer,
                            step,
                            curriculum.index,
                            best_eval_win_rate,
                            args.profile,
                            args.memory_steps,
                        )
                    next_time_scale = args.eval_time_scale if evaluating else args.time_scale
                    controller.restart(curriculum.index, curriculum.current, next_time_scale)
                    episode += 1
                    waiting_for_round = True
                    previous_packet = None
                    previous_state_sequence = None
                    previous_action = None
                    state_history.clear()
                    continue

                epsilon = 0.0 if evaluating else linear_schedule(
                    step - exploration_step_offset,
                    exploration_start,
                    args.epsilon_end,
                    args.epsilon_decay_steps,
                )
                action = choose_action(model, current_state_sequence, epsilon, device)
                active_time_scale = args.eval_time_scale if evaluating else args.time_scale
                controller.apply(action, active_time_scale)
                metrics.action_counts[ACTIONS[action]] += 1
                metrics.report(
                    step,
                    episode,
                    packet,
                    action,
                    epsilon,
                    beta,
                    len(replay),
                    episode_reward,
                    args.stats_interval,
                    curriculum.current,
                    evaluating,
                    best_eval_win_rate,
                )
                previous_packet = packet
                previous_state_sequence = current_state_sequence
                previous_action = action
                state_history.append(current_state)
                last_action_time = now
        except KeyboardInterrupt:
            print("\nTrainer stopped.", flush=True)
        finally:
            controller.close()
            if not args.eval:
                save_checkpoint(
                    args.model,
                    model,
                    optimizer,
                    step,
                    curriculum.index,
                    best_eval_win_rate,
                    args.profile,
                    args.memory_steps,
                )


if __name__ == "__main__":
    main()
