"""Backend Evaluator"""

from __future__ import annotations
from collections.abc import Callable
import numpy as np

from qiskit.transpiler import CouplingMap
from qiskit.providers import Backend

from .metric_evaluators import evaluate_fidelity
from .qubit_subset_finders import find_lines

def argsort(seq):
    # http://stackoverflow.com/questions/3071415/efficient-method-to-calculate-the-rank-vector-of-a-list-in-python
    return sorted(range(len(seq)), key=lambda i:seq[i])


class BackendEvaluator:
    """
    Finds best subset of qubits for a given device that maximizes a given
    metric for a given geometry.
    This subset can be provided as an initial_layout for the SwapStrategy
    transpiler pass.
    """

    def __init__(self, backend: Backend):
        self.backend = backend
        if backend.version == 2:
            coupling_map = CouplingMap(backend.coupling_map)
        else:
            coupling_map = CouplingMap(backend.configuration().coupling_map)
        self.coupling_map = coupling_map
        if not self.coupling_map.is_symmetric:
            self.coupling_map.make_symmetric()

    def evaluate(
        self,
        num_qubits: int,
        subset_finder: Callable | None = None,
        metric_eval: Callable | None = None,
        verbose: bool = False
    ):
        """
        Args:
            num_qubits: the number of qubits
            subset_finder: callable, will default to "find_line"
            metric_eval: callable, will default to "evaluate_fidelity"
        """

        if metric_eval is None:
            metric_eval = evaluate_fidelity

        if subset_finder is None:
            subset_finder = find_lines

        # TODO: add callbacks
        qubit_subsets = subset_finder(num_qubits, self.backend)

        # evaluating the subsets
        scores = [
            metric_eval(subset, self.backend, self.coupling_map.get_edges(), verbose=False)
            for subset in qubit_subsets
        ]
        if verbose:
            # num_metrics = len(scores[0])
            print("ALL SCORES")
            order = argsort(scores)[::-1]
            for index in order:
                print(f"{scores[index]}", qubit_subsets[index])

        # Return the best subset sorted by score
        best_subset, best_score = max(zip(qubit_subsets, scores), key=lambda x: x[1])
        # num_subsets = len(qubit_subsets)

        return best_subset, best_score, qubit_subsets, scores
    
