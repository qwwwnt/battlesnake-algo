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
from itertools import product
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
TACTICAL_DEATH_PENALTY = 16_000
MAX_TACTICAL_COMBOS = 96
MAX_FOOD_RACE_PENALTY = 140


def get_info() -> Dict[str, str]:
    """Appearance + metadata returned from ``GET /``."""
    return {
        "apiversion": "1",
        "author": "hackathon",
        "color": "#6434eb",
        "head": "smart-caterpillar",
        "tail": "weight",
        "version": "0.4.0-local",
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
    enemy_lengths = [_snake_length(snake) for snake in board["snakes"] if snake["id"] != you["id"]]
    max_enemy_length = max(enemy_lengths) if enemy_lengths else 0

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
        my_next_body = _advance_body(my_body, nxt, ate_food)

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

        score += _food_score(
            nxt,
            foods,
            board["snakes"],
            you["id"],
            blocked_after,
            width,
            height,
            health,
            my_length,
            max_enemy_length,
        )
        score += _tail_score(nxt, my_body, blocked_after, width, height, health)
        score += _future_mobility_score(nxt, blocked_after, width, height)
        score += _position_score(nxt, width, height)
        score += _territory_score(nxt, board["snakes"], you["id"], len(my_next_body), blocked_after, width, height)
        score -= _enemy_pressure(nxt, board["snakes"], you["id"], my_length)
        score -= _tactical_risk_score(nxt, my_next_body, game_state, foods, width, height)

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


def _flood_fill(
    start: Point,
    occupied: Set[Point],
    width: int,
    height: int,
    limit: Optional[int] = None,
) -> int:
    """Count open cells reachable from ``start``."""
    seen: Set[Point] = {start}
    stack: List[Point] = [start]
    count = 0
    while stack:
        x, y = stack.pop()
        count += 1
        if limit is not None and count >= limit:
            return count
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
    my_length: int,
    max_enemy_length: int,
) -> float:
    if not foods:
        return 0.0

    score = 0.0
    for food in foods:
        dist = _bfs_distance(start, {food}, occupied, width, height)
        if dist is None:
            continue

        my_total_dist = dist + 1
        contested_penalty = _food_race_penalty(food, my_total_dist, snakes, my_id, my_length)

        if health <= STARVING_HEALTH:
            weight = 170
            distance_cost = 16
            contest_scale = 0.35
        elif health <= HUNGRY_HEALTH:
            weight = 95
            distance_cost = 10
            contest_scale = 0.6
        else:
            length_deficit = max(0, max_enemy_length - my_length)
            weight = 22 + min(42, length_deficit * 8)
            distance_cost = 4
            contest_scale = 1.0

        score += max(0.0, weight - dist * distance_cost - contested_penalty * contest_scale)
        if health > HUNGRY_HEALTH and max_enemy_length > my_length and contested_penalty == 0:
            score += max(0.0, (max_enemy_length - my_length) * 5 - dist * 2)
        if dist == 0 and health > STARVING_HEALTH:
            score -= contested_penalty * 0.45

    return score


def _food_race_penalty(
    food: Point,
    my_total_dist: int,
    snakes: List[Dict],
    my_id: str,
    my_length: int,
) -> float:
    """Penalty for food another snake can reach as fast as us."""
    penalty = 0.0
    for snake in snakes:
        if snake["id"] == my_id:
            continue

        enemy_dist = _manhattan(_snake_head(snake), food)
        enemy_length = _snake_length(snake)
        enemy_is_dangerous = enemy_length >= my_length

        if enemy_dist < my_total_dist:
            penalty += 55 if enemy_is_dangerous else 18
        elif enemy_dist == my_total_dist:
            penalty += 90 if enemy_is_dangerous else 30
        elif enemy_dist == my_total_dist + 1 and enemy_length > my_length:
            penalty += 18

    return min(MAX_FOOD_RACE_PENALTY, penalty)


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
        return -180.0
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
                pressure += 360 + max(0, enemy_length - my_length) * 18
            elif dist == 2:
                pressure += 55 + max(0, enemy_length - my_length) * 7
            elif dist == 3 and enemy_length > my_length:
                pressure += 16
        else:
            if dist == 1:
                pressure -= 60
    return pressure


def _territory_score(
    start: Point,
    snakes: List[Dict],
    my_id: str,
    my_length: int,
    occupied: Set[Point],
    width: int,
    height: int,
) -> float:
    """Estimate how much board territory is closer to us than to opponents."""
    sources: List[Tuple[str, Point, int]] = [("you", start, my_length)]
    enemy_lengths: List[int] = []

    for snake in snakes:
        if snake["id"] == my_id:
            continue
        head = (snake["head"]["x"], snake["head"]["y"])
        length = _snake_length(snake)
        sources.append((snake["id"], head, length))
        enemy_lengths.append(length)

    if not enemy_lengths:
        return 0.0

    owner: Dict[Point, Optional[str]] = {}
    distance: Dict[Point, int] = {}
    queue = deque()

    for source_id, point, _length in sources:
        if not _in_bounds(point, width, height):
            continue
        owner[point] = source_id
        distance[point] = 0
        queue.append((point, source_id, 0))

    source_points = {point for _source_id, point, _length in sources}

    while queue:
        point, source_id, dist = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            nbr = (point[0] + dx, point[1] + dy)
            if not _in_bounds(nbr, width, height):
                continue
            if nbr in occupied and nbr not in source_points:
                continue

            next_dist = dist + 1
            if nbr not in distance:
                distance[nbr] = next_dist
                owner[nbr] = source_id
                queue.append((nbr, source_id, next_dist))
            elif distance[nbr] == next_dist and owner[nbr] != source_id:
                owner[nbr] = None

    mine = 0
    enemy = 0
    tied = 0
    for cell_owner in owner.values():
        if cell_owner == "you":
            mine += 1
        elif cell_owner is None:
            tied += 1
        else:
            enemy += 1

    score = mine * 1.8 - enemy * 0.35 - tied * 0.15
    if my_length > max(enemy_lengths):
        score += tied * 0.25
    return score


def _tactical_risk_score(
    start: Point,
    my_next_body: List[Point],
    game_state: Dict,
    foods: List[Point],
    width: int,
    height: int,
) -> float:
    """Score one simultaneous enemy move ahead.

    This deliberately stays shallow. The goal is to spot immediate head-to-head
    losses and moves that leave us with no escape after likely enemy responses.
    """
    board = game_state["board"]
    you = game_state["you"]
    my_id = you["id"]
    my_length = len(my_next_body)
    food_set = set(foods)
    current_occupied = _occupied_cells(board["snakes"], foods, my_id)

    enemy_options = []
    for snake in board["snakes"]:
        if snake["id"] == my_id:
            continue
        options = _legal_enemy_options(snake, current_occupied, food_set, width, height)
        if options:
            enemy_options.append((snake, options))

    if not enemy_options:
        return 0.0

    combo_count = 1
    for _snake, options in enemy_options:
        combo_count *= len(options)
    if combo_count > MAX_TACTICAL_COMBOS:
        enemy_options = sorted(enemy_options, key=lambda item: _manhattan(start, _snake_head(item[0])))[:3]

    deaths = 0
    total = 0
    min_escape_count = 4
    escape_count_sum = 0
    min_escape_area = width * height

    option_lists = [options for _snake, options in enemy_options]
    for combo in product(*option_lists):
        total += 1
        dead = False
        enemy_bodies_after: List[List[Point]] = []

        for (snake, _options), enemy_head in zip(enemy_options, combo):
            enemy_body = _advance_body(_body_points(snake), enemy_head, enemy_head in food_set)
            enemy_length = len(enemy_body)

            if enemy_head == start:
                if enemy_length >= my_length:
                    dead = True
                    break
                continue

            enemy_bodies_after.append(enemy_body)

        if not dead:
            for enemy_body in enemy_bodies_after:
                if start in enemy_body[1:]:
                    dead = True
                    break

        if dead:
            deaths += 1
            continue

        occupied_after = set(my_next_body[1:])
        enemy_heads_after: List[Tuple[Point, int]] = []
        for enemy_body in enemy_bodies_after:
            occupied_after.update(enemy_body)
            enemy_heads_after.append((enemy_body[0], len(enemy_body)))

        escape_count, best_area = _escape_options(
            start,
            my_next_body,
            enemy_heads_after,
            occupied_after,
            width,
            height,
        )
        min_escape_count = min(min_escape_count, escape_count)
        escape_count_sum += escape_count
        min_escape_area = min(min_escape_area, best_area)

    if total == 0:
        return 0.0

    death_ratio = deaths / total
    risk = death_ratio * TACTICAL_DEATH_PENALTY

    surviving = total - deaths
    if surviving == 0:
        return risk + 5_000

    avg_escape_count = escape_count_sum / surviving
    if min_escape_count == 0:
        risk += 2_400
    elif min_escape_count == 1:
        risk += 700
    if avg_escape_count < 1.5:
        risk += 340

    if min_escape_area < my_length + 2:
        risk += (my_length + 2 - min_escape_area) * 120

    return risk


def _legal_enemy_options(
    snake: Dict,
    occupied: Set[Point],
    foods: Set[Point],
    width: int,
    height: int,
) -> List[Point]:
    head = _snake_head(snake)
    options: List[Point] = []
    for dx, dy in DIRECTIONS.values():
        nxt = (head[0] + dx, head[1] + dy)
        if not _in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        options.append(nxt)

    if not options:
        return []

    # Prefer realistic moves when limiting the tactical search later.
    options.sort(key=lambda point: _enemy_option_priority(point, foods), reverse=True)
    return options


def _enemy_option_priority(point: Point, foods: Set[Point]) -> int:
    if point in foods:
        return 3
    if any(_manhattan(point, food) <= 1 for food in foods):
        return 2
    return 1


def _escape_options(
    head: Point,
    my_body: List[Point],
    enemy_heads: List[Tuple[Point, int]],
    occupied: Set[Point],
    width: int,
    height: int,
) -> Tuple[int, int]:
    count = 0
    best_area = 0
    my_length = len(my_body)
    danger = set()
    for enemy_head, enemy_length in enemy_heads:
        if enemy_length < my_length:
            continue
        for dx, dy in DIRECTIONS.values():
            danger.add((enemy_head[0] + dx, enemy_head[1] + dy))

    next_occupied = set(occupied)
    if my_body:
        next_occupied.discard(my_body[-1])

    escape_moves: List[Point] = []
    for dx, dy in DIRECTIONS.values():
        nxt = (head[0] + dx, head[1] + dy)
        if not _in_bounds(nxt, width, height):
            continue
        if nxt in next_occupied:
            continue
        if nxt in danger:
            continue
        count += 1
        escape_moves.append(nxt)

    area_limit = my_length + 2
    for move in escape_moves:
        area = _flood_fill(move, next_occupied, width, height, limit=area_limit)
        best_area = max(best_area, area)

    return count, best_area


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


def _advance_body(body: List[Point], next_head: Point, ate_food: bool) -> List[Point]:
    if ate_food:
        return [next_head] + body
    return [next_head] + body[:-1]


def _snake_head(snake: Dict) -> Point:
    return (snake["head"]["x"], snake["head"]["y"])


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
