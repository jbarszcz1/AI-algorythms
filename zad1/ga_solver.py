import numpy as np
from abc import ABC, abstractmethod


class Solver(ABC):
    """A solver. It may be initialized with some hyperparameters."""

    @abstractmethod
    def get_parameters(self):
        """Returns a dictionary of hyperparameters"""
        ...

    @abstractmethod
    def solve(self, problem, x0, *args, **kwargs):
        """
        A method that solves the given problem for given initial solution.
        It may accept or require additional parameters.
        Returns the solution and may return additional info.
        """
        ...


class GASolver(Solver):

    def __init__(self, mi=100, pm=0.1, pc=0.7, tmax=5000):
        self.mi = mi
        self.pm = pm
        self.pc = pc
        self.tmax = tmax

    def get_parameters(self):
        return {
            'mi': self.mi,
            'pm': self.pm,
            'pc': self.pc,
            'tmax': self.tmax,
        }

    def solve(self, problem, x0, *args, **kwargs):

        if isinstance(x0, list):
            P = x0
        else:
            P = [x0.copy() for _ in range(self.mi)]

        t = 0
        o = self._grade_population(problem, P)
        x_best, o_best = self._find_best_individual(P, o)
        best_generation = 0

        while t < self.tmax:
            R = self._reproduction(P, o, self.mi)
            M = self._crossover_and_mutation(R, self.pm, self.pc)
            o = self._grade_population(problem, M)
            x_new_best, o_new_best = self._find_best_individual(M, o)

            if o_new_best > o_best:
                o_best = o_new_best
                x_best = x_new_best.copy()
                best_generation = t

            P = M

            if t % 25 == 0:
                distance = np.sqrt(-o_best)
                print(f"Generation {t}: Best fitness = {o_best:,.2f}, Distance = {distance:,.2f}m".replace(".", ","))

            t += 1

        result = {
            'solution': x_best,
            'fitness': o_best,
            'generation': best_generation,
        }

        return result

    def _grade_population(self, q, P):
        P_array = np.array(P)
        o = q(P_array)
        return o

    def _find_best_individual(self, P, o):
        o_best = np.max(o)
        index = np.argmax(o)
        x_best = P[index].copy()
        return (x_best, o_best)

    def _reproduction(self, P, o, mi):
        o_shifted = o - np.min(o) + 1e-9
        grades_sum = np.sum(o_shifted)
        probs = o_shifted / grades_sum

        R = []
        for i in range(mi):
            index = np.random.choice(mi, p=probs)
            R.append(P[index].copy())
        return R

    def _crossover_and_mutation(self, R, pm, pc):

        indexes = np.random.permutation(len(R))
        children = []
        # Crossover
        R_shuffled = [R[i] for i in indexes]
        for i in range(0, len(R_shuffled), 2):
            parent1 = R_shuffled[i]
            parent2 = R_shuffled[i + 1]
            if np.random.rand() < pc:
                point = np.random.randint(1, len(parent1))
                child1 = np.concatenate([parent1[:point].copy(), parent2[point:].copy()])
                child2 = np.concatenate([parent2[:point].copy(), parent1[point:].copy()])
            else:
                child1 = parent1.copy()
                child2 = parent2.copy()

            children.append(child1)
            children.append(child2)

        # Mutation
        for i in range(len(children)):
            if np.random.rand() < pm:
                index = np.random.randint(children[i].size)
                bit = children[i][index]
                if bit == 1:
                    children[i][index] = 0
                else:
                    children[i][index] = 1
        return children
