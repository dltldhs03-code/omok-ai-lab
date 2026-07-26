import unittest

import numpy as np

from app.bots import line_profile
from app.omok_game import OmokGame
from training.dataset import completed_winner
from training.generate_tactics import make_sample
from training.prepare_gomocup import parse_psq


class TrainingDataTests(unittest.TestCase):
    def test_zero_coordinate_keeps_turn_parity(self):
        sequence = [0, -15, 1, -16, 2, -17, 3, -18, 4]
        self.assertEqual(completed_winner(sequence), 1)

    def test_psq_is_one_based_and_parsed(self):
        text = "\n".join(
            [
                "Piskvorky 15x15, 5 in row",
                "1,1,0",
                "1,2,0",
                "2,1,0",
                "2,2,0",
                "3,1,0",
                "3,2,0",
                "4,1,0",
                "4,2,0",
                "5,1,0",
                "Engine names:",
            ]
        )
        self.assertEqual(parse_psq(text), [0, -15, 1, -16, 2, -17, 3, -18, 4])

    def test_generated_tactics_have_legal_target(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            board, current, move, _ = make_sample(rng)
            row, col = divmod(int(move), 15)
            self.assertEqual(board[row, col], 0)
            game = OmokGame()
            game.board = [
                [None if value == 0 else ("black" if value == 1 else "white")
                 for value in values]
                for values in board
            ]
            # The generator's target must create or answer a meaningful line.
            own = line_profile(game, (row, col), "black" if current == 1 else "white")
            enemy = line_profile(game, (row, col), "white" if current == 1 else "black")
            self.assertGreaterEqual(max(own[2], enemy[2]), 3)


if __name__ == "__main__":
    unittest.main()
