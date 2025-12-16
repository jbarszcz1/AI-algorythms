import numpy as np
import random
from copy import copy


def minimax(position, depth, alpha, beta, maximizingPlayer, get_score, mv_return):
    best_move = None
    if depth == 0 or position.is_finished():
        return get_score(position)

    if maximizingPlayer:
        best_move = None
        maxEval = -np.inf
        possible_posiotion = position.get_moves()
        random.shuffle(possible_posiotion)
        for possible_move in possible_posiotion:
            position_copy = copy(position)
            child = position_copy.make_move(possible_move)
            if child._current_player == position._current_player:
                eval = minimax(child, depth, alpha, beta, True, get_score, False)
            else:
                eval = minimax(child, depth-1, alpha, beta, False, get_score, False)
            if eval > maxEval:
                maxEval = eval
                best_move = possible_move
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        if mv_return:
            return maxEval, best_move
        return maxEval
    else:
        best_move = None
        minEval = np.inf
        possible_posiotion = position.get_moves()
        random.shuffle(possible_posiotion)
        for possible_move in possible_posiotion:
            position_copy = copy(position)
            child = position_copy.make_move(possible_move)
            if child._current_player == position._current_player:
                eval = minimax(child, depth, alpha, beta, False, get_score, False)  # jezeli wynik sie zmienil to dalej jest twoj ruch
            else:
                eval = minimax(child, depth-1, alpha, beta, True, get_score, False)
            if eval < minEval:
                minEval = eval
                best_move = possible_move
            beta = min(beta, eval)
            if beta <= alpha:
                break
        if mv_return:
            return minEval, best_move
        return minEval
