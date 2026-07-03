"""Heuristic move-selection logic for the Battlesnake.

Everything flows through :func:`choose_move`, which takes the raw game state
and returns one of ``"up" | "down" | "left" | "right"``.

Board coordinates: ``(0, 0)`` is the bottom-left corner.
  up    -> y + 1
  down  -> y - 1
  left  -> x - 1
  right -> x + 1

Game-state schema reference: https://docs.battlesnake.com/api
"""

from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

Point = Tuple[int, int]

DIRECTIONS: Dict[str, Point] = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}

HEAD_TO_HEAD_PENALTY = 25_000
LOW_SPACE_PENALTY = 500
HAZARD_PENALTY = 140
HUNGRY_HEALTH = 60
STARVING_HEALTH = 30


def get_info() -> Dict[str, str]:
    """Appearance + metadata returned from ``GET /``."""
    return {
        "apiversion": "1",
        "author": "hackathon",
        "color": "#6434eb",
        "head": "smart-caterpillar",
        "tail": "weight",
        "version": "0.2.0-local",
    }


def choose_move(game_state: Dict) -> str:
    """Return the next move using the hand-written heuristic."""
    return choose_move_heuristic(game_state)


def choose_move_heuristic(game_state: Dict) -> str:
    """Return the next move for the current turn."""
    board = game_state["board"]
    you = game_state["you"]
    width: int = board["width"]
    height: int = board["height"]

    head: Point = (you["head"]["x"], you["head"]["y"])
    my_body = _body_points(you)
    my_length: int = _snake_length(you)
    health: int = you["health"]

    foods = [(f["x"], f["y"]) for f in board.get("food", [])]
    hazards = {(h["x"], h["y"]) for h in board.get("hazards", [])}
    occupied = _occupied_cells(board["snakes"], foods, you["id"])
    danger = _head_to_head_cells(board["snakes"], you["id"], my_length)
    attack = _attack_cells(board["snakes"], you["id"], my_length)

    best_move = None
    best_score = float("-inf")

    for move, (dx, dy) in DIRECTIONS.items():
        nxt = (head[0] + dx, head[1] + dy)

        if not _in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue

        ate_food = nxt in foods
        blocked_after = set(occupied)
        if ate_food and my_body:
            blocked_after.add(my_body[-1])

        space = _flood_fill(nxt, blocked_after, width, height)
        score = float(space) * 3.0

        if space < my_length + 2:
            score -= LOW_SPACE_PENALTY + (my_length + 2 - space) * 200
        elif space < my_length * 2:
            score -= (my_length * 2 - space) * 20

        if nxt in danger:
            score -= HEAD_TO_HEAD_PENALTY

        if nxt in attack:
            score += 120

        score += _food_score(nxt, foods, board["snakes"], you["id"], blocked_after, width, height, health)
        score += _tail_score(nxt, my_body, blocked_after, width, height, health)
        score += _future_mobility_score(nxt, blocked_after, width, height)
        score += _position_score(nxt, width, height)
        score -= _enemy_pressure(nxt, board["snakes"], you["id"], my_length)

        if nxt in hazards:
            score -= HAZARD_PENALTY
            if health <= STARVING_HEALTH:
                score -= HAZARD_PENALTY

        if score > best_score:
            best_score = score
            best_move = move

    # No safe move found -> we're cornered. Move up and hope for the best.
    return best_move or "up"


def _occupied_cells(snakes: List[Dict], foods: Iterable[Point], my_id: str) -> Set[Point]:
    """Cells currently filled by snake bodies.

    Tails usually move away before our next turn, so treating every tail as
    solid makes the bot overly timid. We free our own tail and free enemy tails
    unless that enemy could immediately eat this turn.
    """
    food_set = set(foods)
    occupied: Set[Point] = set()
    for snake in snakes:
        body = _body_points(snake)
        for idx, point in enumerate(body):
            is_tail = idx == len(body) - 1
            if is_tail and _tail_likely_moves(snake, food_set, my_id):
                continue
            occupied.add(point)
    return occupied


def _head_to_head_cells(snakes: List[Dict], my_id: str, my_length: int) -> Set[Point]:
    """Cells adjacent to enemy heads that are >= our length.

    Moving onto one of these risks a head-to-head collision we would lose or
    tie, so they are heavily penalized (but not forbidden — sometimes it's the
    only move).
    """
    danger: Set[Point] = set()
    for snake in snakes:
        if snake["id"] == my_id:
            continue
        if _snake_length(snake) < my_length:
            continue
        ehead = (snake["head"]["x"], snake["head"]["y"])
        for dx, dy in DIRECTIONS.values():
            danger.add((ehead[0] + dx, ehead[1] + dy))
    return danger


def _attack_cells(snakes: List[Dict], my_id: str, my_length: int) -> Set[Point]:
    """Cells where a head-to-head could kill a shorter enemy."""
    attack: Set[Point] = set()
    for snake in snakes:
        if snake["id"] == my_id:
            continue
        if _snake_length(snake) >= my_length:
            continue
        ehead = (snake["head"]["x"], snake["head"]["y"])
        for dx, dy in DIRECTIONS.values():
            attack.add((ehead[0] + dx, ehead[1] + dy))
    return attack


def _flood_fill(start: Point, occupied: Set[Point], width: int, height: int) -> int:
    """Count open cells reachable from ``start``."""
    seen: Set[Point] = {start}
    stack: List[Point] = [start]
    count = 0
    while stack:
        x, y = stack.pop()
        count += 1
        for dx, dy in DIRECTIONS.values():
            nbr = (x + dx, y + dy)
            if nbr in seen:
                continue
            if not _in_bounds(nbr, width, height):
                continue
            if nbr in occupied:
                continue
            seen.add(nbr)
            stack.append(nbr)
    return count


def _food_score(
    start: Point,
    foods: List[Point],
    snakes: List[Dict],
    my_id: str,
    occupied: Set[Point],
    width: int,
    height: int,
    health: int,
) -> float:
    if not foods:
        return 0.0

    score = 0.0
    for food in foods:
        dist = _bfs_distance(start, {food}, occupied, width, height)
        if dist is None:
            continue

        enemy_dist = _closest_enemy_head_distance(food, snakes, my_id)
        contested_penalty = 0
        if enemy_dist is not None and enemy_dist < dist:
            contested_penalty = 30

        if health <= STARVING_HEALTH:
            weight = 170
            distance_cost = 16
        elif health <= HUNGRY_HEALTH:
            weight = 95
            distance_cost = 10
        else:
            weight = 22
            distance_cost = 4

        score += max(0.0, weight - dist * distance_cost - contested_penalty)

    return score


def _tail_score(
    start: Point,
    my_body: List[Point],
    occupied: Set[Point],
    width: int,
    height: int,
    health: int,
) -> float:
    if len(my_body) < 3:
        return 0.0

    tail = my_body[-1]
    dist = _bfs_distance(start, {tail}, occupied - {tail}, width, height)
    if dist is None:
        return 0.0

    if health <= STARVING_HEALTH:
        return max(0.0, 15.0 - dist)
    return max(0.0, 35.0 - dist * 2.5)


def _future_mobility_score(start: Point, occupied: Set[Point], width: int, height: int) -> float:
    open_neighbors = 0
    for dx, dy in DIRECTIONS.values():
        nbr = (start[0] + dx, start[1] + dy)
        if _in_bounds(nbr, width, height) and nbr not in occupied:
            open_neighbors += 1

    if open_neighbors == 0:
        return -400.0
    if open_neighbors == 1:
        return -120.0
    return open_neighbors * 18.0


def _position_score(point: Point, width: int, height: int) -> float:
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    center_distance = abs(point[0] - center[0]) + abs(point[1] - center[1])
    edge_distance = min(point[0], point[1], width - 1 - point[0], height - 1 - point[1])

    score = -center_distance * 0.8
    if edge_distance == 0:
        score -= 18.0
    elif edge_distance == 1:
        score -= 6.0
    return score


def _enemy_pressure(point: Point, snakes: List[Dict], my_id: str, my_length: int) -> float:
    pressure = 0.0
    for snake in snakes:
        if snake["id"] == my_id:
            continue
        ehead = (snake["head"]["x"], snake["head"]["y"])
        dist = _manhattan(point, ehead)
        enemy_length = _snake_length(snake)

        if enemy_length >= my_length:
            if dist == 1:
                pressure += 300
            elif dist == 2:
                pressure += 40
        else:
            if dist == 1:
                pressure -= 60
    return pressure


def _bfs_distance(
    start: Point,
    targets: Set[Point],
    occupied: Set[Point],
    width: int,
    height: int,
) -> Optional[int]:
    if start in targets:
        return 0

    seen: Set[Point] = {start}
    queue = deque([(start, 0)])
    while queue:
        point, dist = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            nbr = (point[0] + dx, point[1] + dy)
            if nbr in seen:
                continue
            if not _in_bounds(nbr, width, height):
                continue
            if nbr in occupied and nbr not in targets:
                continue
            if nbr in targets:
                return dist + 1
            seen.add(nbr)
            queue.append((nbr, dist + 1))
    return None


def _closest_enemy_head_distance(point: Point, snakes: List[Dict], my_id: str) -> Optional[int]:
    distances = []
    for snake in snakes:
        if snake["id"] == my_id:
            continue
        head = (snake["head"]["x"], snake["head"]["y"])
        distances.append(_manhattan(point, head))
    if not distances:
        return None
    return min(distances)


def _body_points(snake: Dict) -> List[Point]:
    return [(seg["x"], seg["y"]) for seg in snake.get("body", [])]


def _snake_length(snake: Dict) -> int:
    return int(snake.get("length", len(snake.get("body", []))))


def _tail_likely_moves(snake: Dict, foods: Set[Point], my_id: str) -> bool:
    if snake["id"] == my_id:
        return True
    head = (snake["head"]["x"], snake["head"]["y"])
    return all(_manhattan(head, food) != 1 for food in foods)


def _in_bounds(p: Point, width: int, height: int) -> bool:
    return 0 <= p[0] < width and 0 <= p[1] < height


def _manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
