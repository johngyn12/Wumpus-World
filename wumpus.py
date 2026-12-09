from __future__ import annotations

import argparse
import random
from collections import deque
from dataclasses import dataclass


Cell = tuple[int, int]

# Heading indices: East, North, West, South
DIRECTIONS = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
)

HEADING_NAMES = ("E", "N", "W", "S")


def adjacent(cell: Cell, size: int) -> list[Cell]:
    """Return orthogonally adjacent cells inside the map."""
    x, y = cell

    return [
        (x + dx, y + dy)
        for dx, dy in DIRECTIONS
        if 1 <= x + dx <= size
        and 1 <= y + dy <= size
    ]


def arrow_ray(
    cell: Cell,
    heading: int,
    size: int,
) -> list[Cell]:
    """Return cells traversed by an arrow until the boundary."""
    x, y = cell
    dx, dy = DIRECTIONS[heading]

    result = []
    x += dx
    y += dy

    while 1 <= x <= size and 1 <= y <= size:
        result.append((x, y))
        x += dx
        y += dy

    return result

# DPLL SAT solver

def satisfiable(
    clauses: list[tuple[int, ...]],
) -> bool:
    """
    Positive integer: positive literal.
    Negative integer: negated literal.

    Example:
        [(1, -2), (2,)]
    means:
        (A OR NOT B) AND B
    """

    def assign(current_clauses, literal):
        """
        Set literal to True:
        - Remove clauses satisfied by literal.
        - Remove its negation from remaining clauses.
        """
        return [
            tuple(
                value
                for value in clause
                if value != -literal
            )
            for clause in current_clauses
            if literal not in clause
        ]

    def solve(current_clauses):
        # Unit propagation.
        while True:
            if not current_clauses:
                return True

            if any(
                len(clause) == 0
                for clause in current_clauses
            ):
                return False

            unit = next(
                (
                    clause[0]
                    for clause in current_clauses
                    if len(clause) == 1
                ),
                None,
            )

            if unit is None:
                break

            current_clauses = assign(
                current_clauses,
                unit,
            )

        # Pure literal elimination.
        literals = {
            literal
            for clause in current_clauses
            for literal in clause
        }

        pure_literal = next(
            (
                literal
                for literal in literals
                if -literal not in literals
            ),
            None,
        )

        if pure_literal is not None:
            return solve(
                assign(current_clauses, pure_literal)
            )

        # Branch on a literal from the shortest clause.
        literal = min(
            current_clauses,
            key=len,
        )[0]

        return (
            solve(assign(current_clauses, literal))
            or solve(assign(current_clauses, -literal))
        )

    return solve(clauses)


# Percepts

@dataclass(frozen=True)
class Percept:
    stench: bool = False
    breeze: bool = False
    glitter: bool = False
    bump: bool = False
    scream: bool = False

    def symbols(self):
        names = (
            "Stench",
            "Breeze",
            "Glitter",
            "Bump",
            "Scream",
        )

        values = (
            self.stench,
            self.breeze,
            self.glitter,
            self.bump,
            self.scream,
        )

        return [
            name if value else None
            for name, value in zip(names, values)
        ]


# Environment

class World:
    """
    Hidden environment.

    The agent does not receive this object or hazard locations.

    Assumptions:
    - Start has no percepts.
    - Pits cannot overlap Wumpus or gold.
    - Wumpus and gold may share a cell.
    - Stench remains after the Wumpus dies.
    """

    def __init__(
        self,
        size: int,
        wumpus: Cell,
        gold: Cell,
        pits=(),
    ):
        if size < 2:
            raise ValueError("Map size must be at least 2.")

        self.size = size
        self.wumpus = wumpus
        self.gold = gold
        self.pits = set(pits)

        cells = {
            (x, y)
            for x in range(1, size + 1)
            for y in range(1, size + 1)
        }

        if (
            wumpus not in cells
            or gold not in cells
            or not self.pits <= cells
        ):
            raise ValueError("Object outside the map.")

        # Empty starting percept requires safe neighbors too.
        forbidden = {
            (1, 1),
            *adjacent((1, 1), size),
        }

        if (
            wumpus in forbidden
            or self.pits & forbidden
            or gold == (1, 1)
        ):
            raise ValueError(
                "Start must have no stench, breeze, or glitter."
            )

        if self.pits & {wumpus, gold}:
            raise ValueError(
                "Pits cannot overlap Wumpus or gold."
            )

        self.position = (1, 1)
        self.heading = 0

        self.alive = True
        self.wumpus_alive = True
        self.arrow = True

        self.has_gold = False
        self.done = False
        self.escaped = False

        self.bump = False
        self.scream = False

        self.score = 0
        self.steps = 0

    @classmethod
    def random(cls, size=4, seed=None):
        """Generate a map conditioned on an empty start percept."""
        if size < 2:
            raise ValueError("Map size must be at least 2.")

        rng = random.Random(seed)

        cells = [
            (x, y)
            for x in range(1, size + 1)
            for y in range(1, size + 1)
        ]

        forbidden = {
            (1, 1),
            *adjacent((1, 1), size),
        }

        wumpus = rng.choice(
            [
                cell
                for cell in cells
                if cell not in forbidden
            ]
        )

        gold = rng.choice(
            [
                cell
                for cell in cells
                if cell != (1, 1)
            ]
        )

        pits = {
            cell
            for cell in cells
            if cell not in forbidden | {wumpus, gold}
            and rng.random() < 0.2
        }

        return cls(size, wumpus, gold, pits)

    def percept(self) -> Percept:
        neighbors = adjacent(
            self.position,
            self.size,
        )

        return Percept(
            stench=self.wumpus in neighbors,
            breeze=bool(
                self.pits.intersection(neighbors)
            ),
            glitter=(
                self.position == self.gold
                and not self.has_gold
            ),
            bump=self.bump,
            scream=self.scream,
        )

    def step(self, action: str) -> Percept:
        if self.done:
            raise RuntimeError("Game has already ended.")

        valid_actions = {
            "Forward",
            "TurnLeft",
            "TurnRight",
            "Grab",
            "Shoot",
            "Climb",
        }

        if action not in valid_actions:
            raise ValueError(
                f"Unknown action: {action}"
            )

        self.steps += 1
        self.score -= 1

        self.bump = False
        self.scream = False

        if action == "TurnLeft":
            self.heading = (self.heading + 1) % 4

        elif action == "TurnRight":
            self.heading = (self.heading - 1) % 4

        elif action == "Forward":
            dx, dy = DIRECTIONS[self.heading]

            destination = (
                self.position[0] + dx,
                self.position[1] + dy,
            )

            inside = (
                1 <= destination[0] <= self.size
                and 1 <= destination[1] <= self.size
            )

            if not inside:
                self.bump = True

            else:
                self.position = destination

                pit = destination in self.pits
                live_wumpus = (
                    self.wumpus_alive
                    and destination == self.wumpus
                )

                if pit or live_wumpus:
                    self.alive = False
                    self.done = True
                    self.score -= 1000

        elif action == "Grab":
            if self.position == self.gold:
                self.has_gold = True

        elif action == "Shoot":
            if self.arrow:
                self.arrow = False

                # Additional to the ordinary action cost.
                self.score -= 10

                cells = arrow_ray(
                    self.position,
                    self.heading,
                    self.size,
                )

                if (
                    self.wumpus_alive
                    and self.wumpus in cells
                ):
                    self.wumpus_alive = False
                    self.scream = True

        elif action == "Climb":
            if self.position == (1, 1):
                self.done = True
                self.escaped = True

                if self.has_gold:
                    self.score += 1000

        return self.percept()

    def reveal(self) -> str:
        """Reveal the map for evaluation after the run."""
        rows = []

        for y in range(self.size, 0, -1):
            row = []

            for x in range(1, self.size + 1):
                cell = (x, y)
                marks = ""

                if cell in self.pits:
                    marks += "P"

                if cell == self.wumpus:
                    marks += (
                        "W"
                        if self.wumpus_alive
                        else "w"
                    )

                if (
                    cell == self.gold
                    and not self.has_gold
                ):
                    marks += "G"

                if cell == self.position:
                    marks += "A"

                row.append(f"{marks or '.':>4}")

            rows.append(" ".join(row))

        return "\n".join(rows)


# Propositional knowledge base

class KnowledgeBase:
    """
    Variables for each cell:
        P: pit
        W: original Wumpus location
        B: breeze
        S: stench

    Rules:
        B(c) <=> OR(P(a) for adjacent a)
        S(c) <=> OR(W(a) for adjacent a)
        Exactly one Wumpus.
    """

    def __init__(self, size: int):
        self.size = size

        self.cells = [
            (x, y)
            for x in range(1, size + 1)
            for y in range(1, size + 1)
        ]

        self.variables = {}

        for name in ("P", "W", "B", "S"):
            for cell in self.cells:
                self.variables[name, cell] = (
                    len(self.variables) + 1
                )

        self.clauses = []
        self.clause_set = set()
        self.cache = {}

        self.visited = set()
        self.dead = False

        # At least one Wumpus.
        wumpus_variables = [
            self.var("W", cell)
            for cell in self.cells
        ]

        self.add(*wumpus_variables)

        # At most one Wumpus.
        for index, first in enumerate(
            wumpus_variables
        ):
            for second in wumpus_variables[index + 1:]:
                self.add(-first, -second)

        for cell in self.cells:
            neighbors = adjacent(cell, size)

            pit_variables = [
                self.var("P", neighbor)
                for neighbor in neighbors
            ]

            wumpus_variables = [
                self.var("W", neighbor)
                for neighbor in neighbors
            ]

            sensor_rules = (
                (
                    self.var("B", cell),
                    pit_variables,
                ),
                (
                    self.var("S", cell),
                    wumpus_variables,
                ),
            )

            for sensor, hazards in sensor_rules:
                # Sensor -> at least one adjacent hazard.
                self.add(-sensor, *hazards)

                # Each adjacent hazard -> sensor.
                for hazard in hazards:
                    self.add(-hazard, sensor)

            # No pit in the Wumpus square.
            self.add(
                -self.var("P", cell),
                -self.var("W", cell),
            )

        self.add(-self.var("P", (1, 1)))
        self.add(-self.var("W", (1, 1)))

    def var(self, name: str, cell: Cell) -> int:
        return self.variables[name, cell]

    def add(self, *literals):
        clause = tuple(sorted(set(literals)))

        if clause not in self.clause_set:
            self.clause_set.add(clause)
            self.clauses.append(clause)
            self.cache.clear()

    def entails_any(self, literals) -> bool:
        """
        Test whether KB entails a disjunction.

        KB |= (a OR b)
        iff
        KB AND NOT a AND NOT b is unsatisfiable.
        """
        key = tuple(sorted(set(literals)))

        if key not in self.cache:
            assumptions = [
                (-literal,)
                for literal in key
            ]

            self.cache[key] = not satisfiable(
                self.clauses + assumptions
            )

        return self.cache[key]

    def entails(self, literal: int) -> bool:
        return self.entails_any([literal])

    def observe(
        self,
        cell: Cell,
        percept: Percept,
    ):
        if percept.scream:
            self.dead = True

        self.visited.add(cell)

        # Surviving a visit proves there is no pit.
        self.add(-self.var("P", cell))

        # Before the Wumpus dies, survival also excludes it.
        if not self.dead:
            self.add(-self.var("W", cell))

        observations = (
            ("B", percept.breeze),
            ("S", percept.stench),
        )

        for name, value in observations:
            variable = self.var(name, cell)

            self.add(
                variable if value else -variable
            )

    def safe_cells(self) -> set[Cell]:
        safe = set()

        for cell in self.cells:
            no_pit = self.entails(
                -self.var("P", cell)
            )

            if not no_pit:
                continue

            no_live_wumpus = (
                self.dead
                or self.entails(
                    -self.var("W", cell)
                )
            )

            if no_live_wumpus:
                safe.add(cell)

        return safe


# BFS navigation

def find_route(start, goal_test, safe):
    """
    BFS state: (x, y, heading).

    Each edge corresponds to one action:
        TurnLeft, TurnRight, Forward.

    Forward is allowed only into a proved-safe cell.
    """
    queue = deque([start])
    parent = {start: None}

    while queue:
        state = queue.popleft()

        if goal_test(state):
            actions = []

            while parent[state] is not None:
                previous, action = parent[state]
                actions.append(action)
                state = previous

            return actions[::-1]

        x, y, heading = state
        dx, dy = DIRECTIONS[heading]

        successors = [
            (
                "TurnLeft",
                (x, y, (heading + 1) % 4),
            ),
            (
                "TurnRight",
                (x, y, (heading - 1) % 4),
            ),
        ]

        destination = (x + dx, y + dy)

        if destination in safe:
            successors.append(
                (
                    "Forward",
                    (
                        destination[0],
                        destination[1],
                        heading,
                    ),
                )
            )

        for action, next_state in successors:
            if next_state not in parent:
                parent[next_state] = (state, action)
                queue.append(next_state)

    return None


# Intelligent agent

class Agent:
    def __init__(self, size: int):
        self.size = size
        self.kb = KnowledgeBase(size)

        self.position = (1, 1)
        self.heading = 0

        self.arrow = True
        self.has_gold = False

        self.plan = deque()

        self.last_action = None
        self.last_ray = []

        self.reason = ""

    def act(self, percept: Percept) -> str:
        """
        Receive only percepts, update knowledge,
        and choose the next action.
        """

        # Update internal pose from the previous action.
        if (
            self.last_action == "Forward"
            and not percept.bump
        ):
            dx, dy = DIRECTIONS[self.heading]

            self.position = (
                self.position[0] + dx,
                self.position[1] + dy,
            )

        elif self.last_action == "TurnLeft":
            self.heading = (self.heading + 1) % 4

        elif self.last_action == "TurnRight":
            self.heading = (self.heading - 1) % 4

        elif (
            self.last_action == "Shoot"
            and not percept.scream
        ):
            # A missed shot excludes every cell on its ray.
            for cell in self.last_ray:
                self.kb.add(
                    -self.kb.var("W", cell)
                )

        self.kb.observe(self.position, percept)

        # Glitter takes priority over a previously queued route.
        if percept.glitter and not self.has_gold:
            self.has_gold = True
            self.plan.clear()

            self.reason = (
                "Glitter: grab gold, then return home."
            )

            return self._emit("Grab")

        if not self.plan:
            self._make_plan()

        return self._emit(self.plan.popleft())

    def _emit(self, action: str) -> str:
        self.last_action = action

        if action == "Shoot":
            self.arrow = False

            self.last_ray = arrow_ray(
                self.position,
                self.heading,
                self.size,
            )

        return action

    def _make_plan(self):
        safe = self.kb.safe_cells()

        start = (
            self.position[0],
            self.position[1],
            self.heading,
        )

        if not self.has_gold:
            # Explore the closest reachable safe unvisited cell.
            path = find_route(
                start,
                lambda state: (
                    state[:2] not in self.kb.visited
                ),
                safe,
            )

            if path is not None:
                self.plan.extend(path)

                self.reason = (
                    "Explore a square proved safe by the KB."
                )

                return

            # If safe exploration is exhausted, consider shooting.
            if self.arrow and not self.kb.dead:

                def guaranteed_firing_position(state):
                    cells = arrow_ray(
                        state[:2],
                        state[2],
                        self.size,
                    )

                    if not cells:
                        return False

                    wumpus_literals = [
                        self.kb.var("W", cell)
                        for cell in cells
                    ]

                    # Every model must put Wumpus on this ray.
                    return self.kb.entails_any(
                        wumpus_literals
                    )

                path = find_route(
                    start,
                    guaranteed_firing_position,
                    safe,
                )

                if path is not None:
                    self.plan.extend(
                        path + ["Shoot"]
                    )

                    self.reason = (
                        "Reach a safe firing position "
                        "for a guaranteed hit."
                    )

                    return

        # Return home with gold, or retreat if progress is uncertain.
        path = find_route(
            start,
            lambda state: state[:2] == (1, 1),
            safe,
        )

        if path is None:
            raise RuntimeError(
                "No safe return route. "
                "Check knowledge consistency or pose."
            )

        self.plan.extend(path + ["Climb"])

        if self.has_gold:
            self.reason = "Return home with gold."

        else:
            self.reason = (
                "No proved-safe exploration or guaranteed shot. "
                "Retreat."
            )


# Runner and command-line interface

def run(
    world: World,
    verbose=False,
    max_steps=10000,
):
    agent = Agent(world.size)
    percept = world.percept()

    while not world.done and world.steps < max_steps:
        action = agent.act(percept)

        if verbose:
            print(
                f"{world.steps + 1:3}: "
                f"{world.position} "
                f"{HEADING_NAMES[world.heading]} "
                f"{percept.symbols()} -> {action}"
            )

            print(f"     {agent.reason}")

        percept = world.step(action)

    if world.escaped and world.has_gold:
        outcome = "GOLD"

    elif world.escaped:
        outcome = "RETREAT"

    elif not world.alive:
        outcome = "DEAD"

    else:
        outcome = "LIMIT"

    if verbose:
        print(
            f"\nResult: {outcome}; "
            f"score={world.score}; "
            f"actions={world.steps}"
        )

        print(
            "\nFinal map "
            "(revealed only for evaluation):"
        )

        print(world.reveal())

        print(
            "\nA=agent, P=pit, W=live Wumpus, "
            "w=dead Wumpus, G=gold"
        )

    return outcome, world.score, world.steps


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Wumpus World with propositional logic, "
            "DPLL inference, and BFS."
        )
    )

    parser.add_argument(
        "--size",
        type=int,
        default=4,
        help="Map size n for an n x n map.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of generated maps to evaluate.",
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a fixed 4x4 inference and shooting example.",
    )

    args = parser.parse_args()

    if args.size < 2:
        parser.error("--size must be at least 2.")

    if args.episodes < 1:
        parser.error("--episodes must be at least 1.")

    if args.demo and args.episodes != 1:
        parser.error("--demo requires --episodes 1.")

    counts = {
        "GOLD": 0,
        "RETREAT": 0,
        "DEAD": 0,
        "LIMIT": 0,
    }

    total_score = 0

    for episode in range(args.episodes):
        if args.demo:
            world = World(
                size=4,
                wumpus=(1, 3),
                gold=(1, 3),
                pits={(3, 1), (3, 3)},
            )

        else:
            world = World.random(
                size=args.size,
                seed=args.seed + episode,
            )

        outcome, score, _ = run(
            world,
            verbose=args.episodes == 1,
        )

        counts[outcome] += 1
        total_score += score

    if args.episodes > 1:
        print(f"Episodes: {args.episodes}")
        print(f"Results: {counts}")

        print(
            "Mean score: "
            f"{total_score / args.episodes:.2f}"
        )


if __name__ == "__main__":
    main()
