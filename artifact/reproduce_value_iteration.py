#!/usr/bin/env python3
"""Construct and verify an exact-rational value-iteration certificate.

The benchmark fully specifies a discounted stochastic gridworld. Every reward,
transition probability, Bellman update, increment, margin, Lipschitz constant,
and stopping comparison uses the Python `fractions.Fraction` type.
Floating-point arithmetic does not enter the certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable


ACTIONS = ("north", "east", "south", "west")
DELTAS = {
    "north": (-1, 0),
    "east": (0, 1),
    "south": (1, 0),
    "west": (0, -1),
}
LEFT = {"north": "west", "east": "north", "south": "east", "west": "south"}
RIGHT = {value: key for key, value in LEFT.items()}


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def parse_fraction(text: str) -> Fraction:
    return Fraction(text)


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ExactMDP:
    width: int
    height: int
    gamma: Fraction
    goal: int
    trap: int
    actions: tuple[tuple[str, ...], ...]
    transitions: tuple[tuple[tuple[tuple[int, Fraction, Fraction], ...], ...], ...]

    @property
    def n_states(self) -> int:
        return self.width * self.height

    def specification(self) -> dict:
        records = []
        for state in range(self.n_states):
            action_records = []
            for action, outcomes in zip(self.actions[state], self.transitions[state]):
                action_records.append(
                    {
                        "action": action,
                        "outcomes": [
                            {
                                "next_state": next_state,
                                "probability": fraction_text(probability),
                                "reward": fraction_text(reward),
                            }
                            for next_state, probability, reward in outcomes
                        ],
                    }
                )
            records.append({"state": state, "actions": action_records})
        return {
            "family": "rational_stochastic_gridworld_v1",
            "width": self.width,
            "height": self.height,
            "gamma": fraction_text(self.gamma),
            "goal": self.goal,
            "trap": self.trap,
            "states": records,
        }


def build_gridworld(width: int = 10, height: int = 10, gamma: Fraction = Fraction(9, 10)) -> ExactMDP:
    if width < 3 or height < 3:
        raise ValueError("gridworld dimensions must both be at least three")
    if not 0 < gamma < 1:
        raise ValueError("discount factor must lie strictly between zero and one")

    goal = width * height - 1
    trap_row, trap_col = height // 2, width // 2
    trap = trap_row * width + trap_col
    action_sets: list[tuple[str, ...]] = []
    transition_sets: list[tuple[tuple[tuple[int, Fraction, Fraction], ...], ...]] = []
    action_cost = {
        "north": Fraction(0),
        "east": Fraction(-1, 10_000),
        "south": Fraction(-2, 10_000),
        "west": Fraction(-3, 10_000),
    }

    def move(state: int, action: str) -> int:
        row, col = divmod(state, width)
        dr, dc = DELTAS[action]
        row2 = min(height - 1, max(0, row + dr))
        col2 = min(width - 1, max(0, col + dc))
        return row2 * width + col2

    for state in range(width * height):
        if state in (goal, trap):
            action_sets.append(("stay",))
            transition_sets.append((((state, Fraction(1), Fraction(0)),),))
            continue

        state_actions: list[tuple[tuple[int, Fraction, Fraction], ...]] = []
        for action in ACTIONS:
            probabilities: dict[int, Fraction] = {}
            for realised, probability in (
                (action, Fraction(4, 5)),
                (LEFT[action], Fraction(1, 10)),
                (RIGHT[action], Fraction(1, 10)),
            ):
                successor = move(state, realised)
                probabilities[successor] = probabilities.get(successor, Fraction(0)) + probability

            outcomes = []
            for successor in sorted(probabilities):
                reward = Fraction(-1, 100) + action_cost[action]
                if successor == goal:
                    reward += 1
                elif successor == trap:
                    reward -= 1
                outcomes.append((successor, probabilities[successor], reward))
            state_actions.append(tuple(outcomes))
        action_sets.append(ACTIONS)
        transition_sets.append(tuple(state_actions))

    return ExactMDP(
        width=width,
        height=height,
        gamma=gamma,
        goal=goal,
        trap=trap,
        actions=tuple(action_sets),
        transitions=tuple(transition_sets),
    )


def action_values(mdp: ExactMDP, values: tuple[Fraction, ...], state: int) -> tuple[Fraction, ...]:
    result = []
    for outcomes in mdp.transitions[state]:
        result.append(
            sum(
                probability * (reward + mdp.gamma * values[next_state])
                for next_state, probability, reward in outcomes
            )
        )
    return tuple(result)


def bellman_step(mdp: ExactMDP, values: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(max(action_values(mdp, values, state)) for state in range(mdp.n_states))


def transition_l1(mdp: ExactMDP, state: int, first: int, second: int) -> Fraction:
    left = {next_state: probability for next_state, probability, _ in mdp.transitions[state][first]}
    right = {next_state: probability for next_state, probability, _ in mdp.transitions[state][second]}
    return sum(abs(left.get(index, Fraction(0)) - right.get(index, Fraction(0))) for index in left.keys() | right.keys())


@dataclass(frozen=True)
class PolicyCheck:
    policy: tuple[str, ...]
    unique: bool
    certified: bool
    min_normalised_margin: Fraction | None
    min_margin: Fraction | None
    min_lipschitz: Fraction | None


def check_policy(mdp: ExactMDP, values: tuple[Fraction, ...], radius: Fraction) -> PolicyCheck:
    policy: list[str] = []
    normalised: list[Fraction] = []
    raw_margins: list[Fraction] = []
    constants: list[Fraction] = []
    unique = True
    certified = True

    for state in range(mdp.n_states):
        q_values = action_values(mdp, values, state)
        best_value = max(q_values)
        winners = [index for index, value in enumerate(q_values) if value == best_value]
        if len(winners) != 1:
            unique = False
            certified = False
            policy.append("tie")
            continue
        winner = winners[0]
        policy.append(mdp.actions[state][winner])
        for competitor, competitor_value in enumerate(q_values):
            if competitor == winner:
                continue
            margin = best_value - competitor_value
            lipschitz = mdp.gamma * transition_l1(mdp, state, winner, competitor)
            if lipschitz == 0:
                if margin <= 0:
                    unique = False
                    certified = False
                continue
            raw_margins.append(margin)
            constants.append(lipschitz)
            normalised.append(margin / lipschitz)
            if margin <= lipschitz * radius:
                certified = False

    return PolicyCheck(
        policy=tuple(policy),
        unique=unique,
        certified=unique and certified,
        min_normalised_margin=min(normalised) if normalised else None,
        min_margin=min(raw_margins) if raw_margins else None,
        min_lipschitz=min(constants) if constants else None,
    )


def infinity_increment(left: tuple[Fraction, ...], right: tuple[Fraction, ...]) -> Fraction:
    return max(abs(a - b) for a, b in zip(left, right))


def policy_digest(policy: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(policy).encode("ascii")).hexdigest()


def reproduce(mdp: ExactMDP, audit_horizon: int = 180) -> dict:
    if audit_horizon < 2:
        raise ValueError("audit horizon must be at least two")
    start = time.perf_counter()
    specification = mdp.specification()
    mdp_digest = sha256_json(specification)
    values = tuple(Fraction(0) for _ in range(mdp.n_states))
    trace = []
    certification_step: int | None = None
    certified_policy: tuple[str, ...] | None = None
    later_policy_changes = 0

    for step in range(1, audit_horizon + 1):
        next_values = bellman_step(mdp, values)
        increment = infinity_increment(next_values, values)
        radius = mdp.gamma * increment / (1 - mdp.gamma)
        decision = check_policy(mdp, next_values, radius)
        if decision.certified and certification_step is None:
            certification_step = step
            certified_policy = decision.policy
        if certified_policy is not None and decision.policy != certified_policy:
            later_policy_changes += 1
        trace.append(
            {
                "step": step,
                "increment": fraction_text(increment),
                "radius": fraction_text(radius),
                "min_normalised_margin": (
                    None if decision.min_normalised_margin is None else fraction_text(decision.min_normalised_margin)
                ),
                "unique_policy": decision.unique,
                "certified": decision.certified,
                "policy_sha256": policy_digest(decision.policy),
            }
        )
        values = next_values

    if certification_step is None or certified_policy is None:
        raise RuntimeError(f"exact policy certificate did not accept by step {audit_horizon}")

    final_check = check_policy(mdp, values, Fraction(0))
    elapsed = time.perf_counter() - start
    return {
        "schema_version": 2,
        "claim_level": "executable-exact-rational",
        "arithmetic": "fractions.Fraction; no floating-point certificate comparisons",
        "initial_value": {"kind": "constant", "value": "0/1"},
        "mdp_sha256": mdp_digest,
        "mdp": specification,
        "n_states": mdp.n_states,
        "n_nonterminal_actions": len(ACTIONS),
        "audit_horizon": audit_horizon,
        "certification_step": certification_step,
        "certified_policy": list(certified_policy),
        "certified_policy_sha256": policy_digest(certified_policy),
        "final_policy": list(final_check.policy),
        "final_policy_sha256": policy_digest(final_check.policy),
        "post_certificate_policy_changes": later_policy_changes,
        "certificate_policy_matches_audit_horizon": certified_policy == final_check.policy,
        "final_increment": trace[-1]["increment"],
        "elapsed_seconds_observational": elapsed,
        "trace": trace,
    }


def verify_artifact(record: dict) -> None:
    if record.get("schema_version") != 2:
        raise AssertionError("unsupported value-iteration artifact schema")
    if record.get("claim_level") != "executable-exact-rational":
        raise AssertionError("incorrect claim level")
    if record.get("initial_value") != {"kind": "constant", "value": "0/1"}:
        raise AssertionError("unsupported or missing initial value")
    specification = record["mdp"]
    if sha256_json(specification) != record["mdp_sha256"]:
        raise AssertionError("MDP digest mismatch")
    if record["post_certificate_policy_changes"] != 0:
        raise AssertionError("certified policy changed during exact audit")
    if not record["certificate_policy_matches_audit_horizon"]:
        raise AssertionError("certified and final policies differ")
    if policy_digest(record["certified_policy"]) != record["certified_policy_sha256"]:
        raise AssertionError("certified-policy digest mismatch")
    if policy_digest(record["final_policy"]) != record["final_policy_sha256"]:
        raise AssertionError("final-policy digest mismatch")
    accepted = [item["step"] for item in record["trace"] if item["certified"]]
    if not accepted or accepted[0] != record["certification_step"]:
        raise AssertionError("certification step does not match trace")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--width", type=int, default=10, help="grid width")
    parser.add_argument("--height", type=int, default=10, help="grid height")
    parser.add_argument(
        "--gamma",
        default="9/10",
        help="discount factor written as an exact fraction",
    )
    parser.add_argument(
        "--audit-horizon",
        type=int,
        default=180,
        help="number of exact Bellman updates retained in the audit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "value_iteration_exact.json",
        help="path for the exact-rational artifact",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        help="verify an existing artifact instead of reproducing it",
    )
    args = parser.parse_args()

    if args.verify is not None:
        with args.verify.open(encoding="utf-8") as handle:
            verify_artifact(json.load(handle))
        print(f"verified {args.verify}")
        return

    mdp = build_gridworld(args.width, args.height, parse_fraction(args.gamma))
    record = reproduce(mdp, args.audit_horizon)
    verify_artifact(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        f"wrote {args.output}: states={record['n_states']}, "
        f"certificate_step={record['certification_step']}, "
        f"mdp_sha256={record['mdp_sha256']}"
    )


if __name__ == "__main__":
    main()
