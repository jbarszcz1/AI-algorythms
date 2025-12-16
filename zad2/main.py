from two_player_games.games.dots_and_boxes import DotsAndBoxes, DotsAndBoxesMove, DotsAndBoxesState
from two_player_games.player import Player
from copy import copy
from minimax_solver import minimax
import numpy as np


def get_score(state, first_player: Player, second_player: Player):
    scores = state.get_scores()
    p1_score = scores[first_player]
    p2_score = scores[second_player]
    return p1_score - p2_score


def main():
    player1_starts = True  # Zmień na True/False

    game = DotsAndBoxes(size=3)
    print(game)

    if player1_starts:
        maximizing_player = game.first_player
        minimizing_player = game.second_player
    else:
        maximizing_player = game.second_player
        minimizing_player = game.first_player

    # Ustaw głębokości
    player_depths = {
        maximizing_player: 3,  # Gracz maksymalizujący
        minimizing_player: 1 # Gracz minimalizujący
    }

    print(f"Maximizing player: {maximizing_player.char} (depth={player_depths[maximizing_player]})")
    print(f"Minimizing player: {minimizing_player.char} (depth={player_depths[minimizing_player]})")
    print(f"Starting player: {game.state._current_player.char}\n")

    move_number = 0
    while not game.is_finished():
        get_score_fn = lambda state: get_score(state, maximizing_player, minimizing_player)
        position = copy(game.state)

        # Sprawdź czy obecny gracz maksymalizuje
        is_maximizing = game.state._current_player == maximizing_player
        depth = player_depths[game.state._current_player]

        grade, move = minimax(position=position, depth=depth, alpha=-np.Infinity,
        beta=np.Infinity, maximizingPlayer=is_maximizing,
        get_score=get_score_fn, mv_return=True)

        move_number += 1
        player_type = "MAX" if is_maximizing else "MIN"
        #print('\n')
        #print(f"Move {move_number}: Player {game.state._current_player.char} [{player_type}] (depth={depth}), Grade: {grade}")

        game.state = game.state.make_move(move)
        print(game.state)

    # Podsumowanie
    scores = game.state.get_scores()
    print(f"\n=== GAME OVER ===")
    print(f"Player {maximizing_player.char} [MAX] (depth={player_depths[maximizing_player]}): {scores[maximizing_player]} boxes")
    print(f"Player {minimizing_player.char} [MIN] (depth={player_depths[minimizing_player]}): {scores[minimizing_player]} boxes")

    if scores[maximizing_player] > scores[minimizing_player]:
        print(f"Player {maximizing_player.char} [MAX] WINS!")
    elif scores[minimizing_player] > scores[maximizing_player]:
        print(f"Player {minimizing_player.char} [MIN] WINS!")
    else:
        print("DRAW!")


if __name__ == "__main__":
    main()