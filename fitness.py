"""Student-editable fitness function for symmetric co-evolved football."""
from __future__ import annotations

import math

from metrics import MatchReport


def _clip_unit(value: float) -> float:
    """Restrict the value between 0.0 and 1.0."""
    return max(0.0, min(1.0, value))


def calculate_fitness(report: MatchReport, role: str) -> float:
    """ point this at your chosen fitness function"""
    return calculate_fitness_custom(report, role)


def calculate_fitness_follow_ball(report: MatchReport, role: str) -> float:
    """simple fitness function that rewards ball following"""
    player = report.agent(role)

    if player.invalid_state or player.out_of_bounds:
        return 0.0

    time_near_ball = (
        player.ball_proximity_seconds
        / max(report.elapsed_seconds, 1e-9)
    )

    contact_bonus = min(player.ball_contact_events, 4) * 0.1

    return time_near_ball + contact_bonus


def calculate_fitness_complex(report: MatchReport, role: str) -> float:
    """Reward scoring and useful football behaviour for ``blue`` or ``red``.

    A player gets no reward after conceding, becoming invalid, or leaving the
    pitch.  The remaining terms reward moving the ball and player toward that
    player's attacking goal, approaching/contacting the ball, and scoring.
    Students can change this deliberately isolated function for coursework.
    """
    player = report.agent(role)
    if player.invalid_state or player.out_of_bounds:
        return 0.0
    if report.scoring_player not in (None, role):
        return 0.0

    ball_progress = max(
        0.0,
        (player.initial_ball_target_distance - player.minimum_ball_target_distance)
        / max(player.initial_ball_target_distance, 1e-9),
    )
    player_progress = max(
        0.0,
        (player.initial_target_goal_distance - player.minimum_target_goal_distance)
        / max(player.initial_target_goal_distance, 1e-9),
    )
    proximity = min(1.0, player.ball_proximity_seconds /
                    max(report.elapsed_seconds, 1e-9))
    contact = .25 if player.ball_contact_events else 0.0
    goal = 3.0 if report.scoring_player == role else 0.0
    value = goal + min(1.0, ball_progress) + .5 * \
        min(1.0, player_progress) + .5 * proximity + contact
    return float(value) if math.isfinite(value) else 0.0


def calculate_fitness_custom(report: MatchReport, role: str) -> float:
    """
    Custom fitness function designed to encourage goal scoring,
    ball control and active gameplay while discouraging
    undesirable behaviours.
    """

    # Retrieve the evaluated robot's match measurements.
    agent = report.agent(role)

    # Actual elapsed simulation duration.
    elapsed_seconds = report.elapsed_seconds

   

    # Invalid simulation states or robots leaving
    if (
        agent.invalid_state
        or agent.out_of_bounds
        or report.termination_reason == "invalid_state"
    ):
        return 0.0

    # Ball Proximity Reward

    # Calculate the proportion of match time spent within 0.35 metres of the ball. Avoid division by zero.
    if elapsed_seconds > 0:
        proximity_ratio = (
            agent.ball_proximity_seconds / elapsed_seconds
        )
    else:
        proximity_ratio = 0.0

    r1 = 0.75 * _clip_unit(proximity_ratio)

    # ==========================================
    # R2: BALL CONTACT REWARD
    # Maximum reward: 0.40
    # ==========================================

    # Reward each ball contact event with 0.10 points.
    # Only reward a maximum of four contact events.
    r2 = 0.10 * min(agent.ball_contact_events, 4)

    # ==========================================
    # R3: GOAL SCORING REWARD
    # Maximum reward: 5.00
    # ==========================================

    # Reward the robot if its team receives the goal.
    if report.scoring_player == role:
        r3 = 5.0
    else:
        r3 = 0.0

    # ==========================================
    # R4: CONTROLLED BALL PROGRESS REWARD
    # Maximum reward: 1.25
    # ==========================================

    # Normalise controlled ball progress using the
    # 2.56-metre distance between the two goal lines.
    progress_ratio = agent.controlled_ball_progress / 2.56

    # Negative progress receives zero reward.
    # Progress exceeding 2.56m receives the maximum reward.
    r4 = 1.25 * _clip_unit(progress_ratio)

    # ==========================================
    # P1: GOAL CONCEDED PENALTY
    # Maximum deduction: 2.00
    # ==========================================

    # Check whether the opponent has scored.
    if (
        report.scoring_player is not None
        and report.scoring_player != role
    ):
        p1 = 2.0
    else:
        p1 = 0.0

    # ==========================================
    # P2: OWN-GOAL PENALTY
    # Maximum deduction: 1.50
    # ==========================================

    # Additional penalty if the evaluated robot
    # was responsible for an own goal.
    if agent.own_goal:
        p2 = 1.50
    else:
        p2 = 0.0

    # ==========================================
    # P3: STATIONARY COLLISION PENALTY
    # Maximum deduction: 0.75
    # ==========================================

    # The two-second grace period has already been
    # handled inside simulation.py.
    #
    # Two accumulated excess seconds result in
    # the maximum stationary collision penalty.
    collision_ratio = agent.collision_excess_seconds / 2.0

    p3 = 0.75 * _clip_unit(collision_ratio)

    # ==========================================
    # P4: UNCONTROLLED BALL PENALTY
    # Maximum deduction: 0.50
    # ==========================================

    # The 5.61-second grace period has already been
    # handled inside simulation.py.
    #
    # Two accumulated excess seconds result in
    # the maximum uncontrolled ball penalty.
    uncontrolled_ratio = agent.uncontrolled_excess_seconds / 2.0

    p4 = 0.50 * _clip_unit(uncontrolled_ratio)

    # ==========================================
    # P5: BACKWARD BALL MOVEMENT PENALTY
    # Maximum deduction: 0.50
    # ==========================================

    # The 0.15m displacement requirement and
    # 1.5-second grace period have already been
    # handled inside simulation.py.
    #
    # Two accumulated excess seconds result in
    # the maximum backward movement penalty.
    backward_ratio = agent.backward_excess_seconds / 2.0

    p5 = 0.50 * _clip_unit(backward_ratio)

    # ==========================================
    # FINAL FITNESS CALCULATION
    # ==========================================

    # Combine all positive rewards.
    total_rewards = r1 + r2 + r3 + r4

    # Combine all penalty deductions.
    total_penalties = p1 + p2 + p3 + p4 + p5

    # Calculate the final raw fitness score.
    fitness = total_rewards - total_penalties

    return float(fitness) if math.isfinite(fitness) else 0.0
