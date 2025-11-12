from two_player_games.games.dots_and_boxes import DotsAndBoxes, DotsAndBoxesMove
from two_player_games.player import Player
import random
from minimax_solver import minimax
import numpy as np
from copy import copy


def get_score(state, first_player: Player, second_player: Player):
    scores = state.get_scores()
    p1_score = scores[first_player]
    p2_score = scores[second_player]
    return p1_score - p2_score


def main():
    difficulty = int(input("Choose difficulty type 0 for easy 1 for hard"))
    if difficulty == 0:
        depth = 2
    else:
        depth = 4

    game = DotsAndBoxes()
    lvl = "easy" if not difficulty else "hard"
    print(f'You are playing {lvl}, bot is starting')
    while not game.is_finished():
        try:
            print(game)
            player = game.get_current_player()
            if (int(player.char) == 2):
                mv_type = input(" Make a move choose h/v: ")
                coordx = int(input(" Coord of move x "))
                coordy = int(input(" Coord of move y "))
                move = DotsAndBoxesMove(mv_type, (coordx, coordy))
                game.make_move(move)
                print(game)
            # Bot move
            else:
                get_score_fn = lambda state: get_score(state, game.first_player, game.second_player)
                position = copy(game.state)
                grade, move = minimax(position=position, depth=depth, alpha=-np.Infinity,
                beta=np.Infinity, maximizingPlayer=True,
                get_score=get_score_fn, mv_return=True)
                game.make_move(move)
        except (Exception):
            print("Invalid move try again")

    winner = game.get_winner()
    if winner is None:
        print('Draw!')
    else:
        print('Winner: Player ' + winner.char)


if __name__ == "__main__":
    main()
