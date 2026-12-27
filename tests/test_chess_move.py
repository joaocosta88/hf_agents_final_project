from tools.chess_move import chess_best_move


def test_finds_mate_in_one():
    # Back-rank mate: Ra8#
    out = chess_best_move.invoke({"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"})
    assert "Ra8#" in out


def test_rejects_bad_fen():
    assert "Invalid FEN" in chess_best_move.invoke({"fen": "nonsense"})


def test_rejects_illegal_position():
    assert "Illegal position" in chess_best_move.invoke({"fen": "8/8/8/8/8/8/8/8 w - - 0 1"})
