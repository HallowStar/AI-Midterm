"""A small headless first experiment with two evolved football controllers."""
from __future__ import annotations

import random

import numpy as np

from creature import Creature
from metrics import CoevolutionContext
from simulation import Simulation, TrialLayout


def main() -> None:
    random.seed(42)
    np.random.seed(42)

    # Create 2 random 4 neuron creatures
    blue = Creature(gene_count=4)
    red = Creature(gene_count=4)

    # Initialize simulation
    simulation = Simulation(settle_seconds=0.0)

    print(simulation.goal_positions)

    print(simulation.goal_lines)
    print(simulation.pitch_limit)

    goal_distance = abs(
        simulation.goal_lines["blue"] - simulation.goal_lines["red"]
    )

    print("Goal-to-goal distance:", goal_distance, "m")


    context = CoevolutionContext(0, 1, "starter", 0, 2, -1, 0, 0)
    scores, reports = simulation.evaluate_pair(
        blue.dna, red.dna, context,
        [TrialLayout(duration_seconds=.25)],
        retain_traces=True,
    )

    print("Blue controller neurons:", len(blue.dna.neurons))
    print("Red controller neurons:", len(red.dna.neurons))
    print("Wheel actuators per robot:", len(
        simulation.agents["blue"].actuator_ids))
    print("Fitness:", scores)
    print("Report:", reports[0].termination_reason,
        "steps=", reports[0].simulation_steps)

if __name__ == "__main__":
    main()
