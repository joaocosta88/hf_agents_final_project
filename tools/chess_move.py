import time

import chess
from langchain_core.tools import tool

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
MATE = 100_000
TIME_BUDGET = 15.0
MAX_DEPTH = 30
MARGIN = 100  # centipawns, see rank()


class OutOfTime(Exception):
    pass


# negamax + alpha-beta, material only eval, quiescence on captures
class Search:

    def __init__(self, board: chess.Board, seconds: float):
        self.board = board
        self.deadline = time.monotonic() + seconds
        self.nodes = 0

    def _tick(self):
        self.nodes += 1
        if self.nodes % 1024 == 0 and time.monotonic() > self.deadline:
            raise OutOfTime

    def material(self):
        board, score = self.board, 0
        for piece_type, value in PIECE_VALUES.items():
            if value:
                mine = board.pieces_mask(piece_type, board.turn).bit_count()
                theirs = board.pieces_mask(piece_type, not board.turn).bit_count()
                score += value * (mine - theirs)
        return score

    def order_key(self, move):
        # MVV-LVA, then promotions, then checks
        board, score = self.board, 0
        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square) or chess.PAWN  # None for en passant
            score += 10 * PIECE_VALUES[victim] - PIECE_VALUES[board.piece_type_at(move.from_square)] + 10_000
        if move.promotion:
            score += 9_000
        if board.gives_check(move):
            score += 5_000
        return score

    def quiesce(self, alpha, beta):
        self._tick()
        stand_pat = self.material()
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)
        board = self.board
        for move in sorted(board.generate_legal_captures(), key=self.order_key, reverse=True):
            board.push(move)
            score = -self.quiesce(-beta, -alpha)
            board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def search(self, depth, alpha, beta, ply):
        self._tick()
        board = self.board
        if board.is_checkmate():
            return -MATE + ply  # prefer faster mates
        if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(2):
            return 0
        if depth <= 0:
            return self.quiesce(alpha, beta)
        if board.is_check():
            depth += 1
        for move in sorted(board.legal_moves, key=self.order_key, reverse=True):
            board.push(move)
            score = -self.search(depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def rank(self, depth, moves):
        # only moves within MARGIN of the best get an exact score, the rest are
        # upper bounds. good enough for ordering and way faster
        ranked, best = [], -MATE * 2
        for move in moves:
            self.board.push(move)
            score = -self.search(depth - 1, -MATE * 2, -(best - MARGIN), 1)
            self.board.pop()
            ranked.append((move, score))
            best = max(best, score)
        return sorted(ranked, key=lambda pair: pair[1], reverse=True)


def builtin_ranking(board, seconds=TIME_BUDGET):
    """Iterative deepening. Returns ([(move, score), ...] best first, depth reached)."""
    board = board.copy()
    search = Search(board, seconds)
    moves = sorted(board.legal_moves, key=search.order_key, reverse=True)
    ranked, done = [(m, 0) for m in moves], 0
    for depth in range(1, MAX_DEPTH + 1):
        try:
            ranked = search.rank(depth, [m for m, _ in ranked])
        except OutOfTime:
            break
        done = depth
        if ranked[0][1] >= MATE - MAX_DEPTH * 2:  # found a mate, no point going deeper
            break
    return ranked, done


def describe(score):
    if abs(score) >= MATE - 1000:
        plies = MATE - abs(score)
        moves = (plies + 1) // 2
        return f"forced mate in {moves}" if score > 0 else f"gets mated in {moves}"
    return f"{score / 100:+.2f} pawns"


@tool
def chess_best_move(fen: str) -> str:
    """Find the best moves in a chess position, given as a FEN string.

    Read the position from the image yourself and write it as FEN, e.g.
    "6k1/pp3pp1/p3b2p/Q7/3n4/P1BBRqP1/5PP1/6K1 b - - 0 1" (the letter after the
    board says whose turn it is: w or b). The reply shows the board as text:
    compare it with the image and fix the FEN if any piece is wrong. Then it lists
    the best moves in algebraic notation with their evaluation. "forced mate"
    means that move wins by force.
    """
    try:
        board = chess.Board(fen.strip())
    except ValueError as e:
        return f"Invalid FEN: {e}"
    if not board.is_valid():
        return f"Illegal position (status: {board.status().name}). Check the FEN against the image.\n{board}"
    if board.is_game_over():
        return f"The game is already over: {board.result()}.\n{board}"

    lines = [str(board), f"{'White' if board.turn else 'Black'} to move.", ""]
    ranked, depth = builtin_ranking(board)
    lines.append(f"Built-in search (searched {depth} half-moves ahead), best first:")
    for move, score in ranked[:5]:
        lines.append(f"  {board.san(move)}: {describe(score)}")
    return "\n".join(lines)
