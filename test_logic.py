import unittest

from logic import choose_move


def make_snake(snake_id, points, health=100):
    body = [{"x": x, "y": y} for x, y in points]
    return {
        "id": snake_id,
        "name": snake_id,
        "health": health,
        "body": body,
        "head": body[0],
        "length": len(body),
    }


def make_state(you, enemies=None, food=None, width=11, height=11):
    snakes = [you] + list(enemies or [])
    return {
        "game": {
            "id": "test",
            "ruleset": {"name": "standard", "version": "test"},
            "timeout": 500,
        },
        "turn": 0,
        "board": {
            "height": height,
            "width": width,
            "food": [{"x": x, "y": y} for x, y in (food or [])],
            "hazards": [],
            "snakes": snakes,
        },
        "you": you,
    }


class LogicTests(unittest.TestCase):
    def test_returns_valid_direction(self):
        you = make_snake("you", [(5, 5), (5, 4), (5, 3)])
        move = choose_move(make_state(you, food=[(7, 5)]))
        self.assertIn(move, {"up", "down", "left", "right"})

    def test_avoids_wall(self):
        you = make_snake("you", [(0, 5), (0, 4), (0, 3)])
        move = choose_move(make_state(you, food=[(3, 5)]))
        self.assertNotEqual(move, "left")

    def test_avoids_losing_head_to_head(self):
        you = make_snake("you", [(5, 5), (5, 4), (5, 3)])
        enemy = make_snake("enemy", [(7, 5), (8, 5), (9, 5)])
        move = choose_move(make_state(you, enemies=[enemy], food=[(10, 10)]))
        self.assertNotEqual(move, "right")

    def test_starving_snake_takes_adjacent_food(self):
        you = make_snake("you", [(5, 5), (5, 4), (5, 3)], health=20)
        move = choose_move(make_state(you, food=[(6, 5)]))
        self.assertEqual(move, "right")

    def test_avoids_equal_length_contested_food(self):
        you = make_snake("you", [(5, 5), (5, 4), (5, 3)], health=80)
        enemy = make_snake("enemy", [(7, 5), (8, 5), (9, 5)])
        move = choose_move(make_state(you, enemies=[enemy], food=[(6, 5)]))
        self.assertNotEqual(move, "right")

    def test_does_not_enter_tiny_pocket(self):
        you = make_snake("you", [(1, 1), (1, 0), (0, 0), (0, 1)])
        blockers = [
            make_snake("a", [(3, 1), (3, 0), (2, 0)]),
            make_snake("b", [(1, 3), (0, 3), (0, 2)]),
        ]
        move = choose_move(make_state(you, enemies=blockers, food=[(5, 5)], width=7, height=7))
        self.assertIn(move, {"right", "up"})


if __name__ == "__main__":
    unittest.main()
