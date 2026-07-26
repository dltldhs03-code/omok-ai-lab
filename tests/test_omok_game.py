import unittest

from app.omok_game import OmokGame
from app.bots import tactical_override


class OmokGameTests(unittest.TestCase):
    def test_board_is_15_by_15(self):
        game = OmokGame()
        self.assertEqual(len(game.board), 15)
        self.assertTrue(all(len(row) == 15 for row in game.board))

    def test_horizontal_win(self):
        game = OmokGame()
        for col in range(4):
            game.play(7, col)
            game.play(0, col)
        game.play(7, 4)
        self.assertTrue(game.game_over)
        self.assertEqual(game.winner, "black")
        self.assertEqual(len(game.winning_line), 5)

    def test_diagonal_win(self):
        game = OmokGame()
        for index in range(4):
            game.play(index, index)
            game.play(index, 10)
        game.play(4, 4)
        self.assertEqual(game.result, "흑 승")

    def test_occupied_point_is_rejected(self):
        game = OmokGame()
        game.play(7, 7)
        with self.assertRaisesRegex(ValueError, "이미 돌"):
            game.play(7, 7)

    def test_clone_is_independent(self):
        game = OmokGame()
        game.play(7, 7)
        clone = game.clone()
        clone.play(7, 8)
        self.assertIsNone(game.board[7][8])

    def test_tactical_guard_blocks_immediate_win(self):
        game = OmokGame()
        game.board[7][4:8] = ["white"] * 4
        game.turn = "black"
        self.assertIn(tactical_override(game), {(7, 3), (7, 8)})

    def test_tactical_guard_blocks_double_open_three(self):
        game = OmokGame()
        game.board[7][6] = game.board[7][8] = "white"
        game.board[6][7] = game.board[8][7] = "white"
        game.turn = "black"
        self.assertEqual(tactical_override(game), (7, 7))

    def test_tactical_guard_uses_own_forcing_four(self):
        game = OmokGame()
        game.board[7][5:8] = ["black"] * 3
        game.turn = "black"
        self.assertIn(tactical_override(game), {(7, 4), (7, 8)})


if __name__ == "__main__":
    unittest.main()
