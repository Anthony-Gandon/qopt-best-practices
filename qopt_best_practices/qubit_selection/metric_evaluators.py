"""Subset finders. Currently contains reference implementation
to evaluate 2-qubit gate fidelity."""

from __future__ import annotations
from qiskit.providers import Backend
from qiskit.transpiler import CouplingMap
import numpy as np
import rustworkx as rx

TWO_Q_GATES = ["cx", "ecr", "cz"]

def argsort(seq):
    # http://stackoverflow.com/questions/3071415/efficient-method-to-calculate-the-rank-vector-of-a-list-in-python
    return sorted(range(len(seq)), key=lambda i:seq[i])

def evaluate_fidelity(path: list[int], backend: Backend, edges: rx.EdgeList, verbose: bool=False) -> float:
    """Evaluates fidelity on a given list of qubits based on the two-qubit gate error
    for a specific backend.

    Returns:
       Path fidelity.
    """

    two_qubit_fidelity = {}

    if backend.version == 2:
        target = backend.target
        try:
            gate_name = list(set(TWO_Q_GATES).intersection(backend.operation_names))[0]
        except IndexError as exc:
            raise ValueError("Could not identify two-qubit gate") from exc

        for edge in edges:
            try:
                cx_error = target[gate_name][edge].error
            except:  # pylint: disable=bare-except
                cx_error = target[gate_name][edge[::-1]].error

            two_qubit_fidelity[tuple(edge)] = 1 - cx_error
    else:
        props = backend.properties()
        try:
            gate_name = list(set(TWO_Q_GATES).intersection(backend.configuration().basis_gates))[0]
        except IndexError as exc:
            raise ValueError("Could not identify two-qubit gate") from exc

        for edge in edges:
            try:
                cx_error = props.gate_error(gate_name, edge)
            except:  # pylint: disable=bare-except
                cx_error = props.gate_error(gate_name, edge[::-1])

            two_qubit_fidelity[tuple(edge)] = 1 - cx_error

    if not path or len(path) == 1:
        return 0.0

    fidelity = 1.0
    list_fidelities = []
    for idx in range(len(path) - 1):
        fid_idx = two_qubit_fidelity[(path[idx], path[idx + 1])]
        fidelity *= fid_idx
        list_fidelities.append((path[idx], path[idx + 1], fid_idx))

    if verbose:
        print("============")
        print(two_qubit_fidelity)
        print(list_fidelities)
    
    return fidelity


def evaluate_2q_and_readout_fidelities(path: list[int], backend: Backend, edges: rx.EdgeList, verbose: bool=False) -> tuple[float, float]:
    """Evaluates fidelity on a given list of qubits based on the two-qubit gate error
    for a specific backend.

    Returns:
       Path fidelity.
    """

    two_qubit_fidelity = {}

    if backend.version == 2:
        target = backend.target
        try:
            gate_name = list(set(TWO_Q_GATES).intersection(backend.operation_names))[0]
        except IndexError as exc:
            raise ValueError("Could not identify two-qubit gate") from exc

        for edge in edges:
            try:
                cx_error = target[gate_name][edge].error
            except:  # pylint: disable=bare-except
                cx_error = target[gate_name][edge[::-1]].error

            two_qubit_fidelity[tuple(edge)] = 1 - cx_error
    else:
        raise ValueError("BackendV1 not supported")

    if not path or len(path) == 1:
        return (0.0, 0.0)

    fidelity_2q = 1.0
    list_fidelities_2q = []

    fidelity_readout = 1.0
    list_fidelities_readout = []
    
    for idx in range(len(path) - 1):
        # 2Q error
        fid_2q_idx = two_qubit_fidelity[(path[idx], path[idx + 1])]
        fidelity_2q *= fid_2q_idx
        list_fidelities_2q.append((path[idx], path[idx + 1], fid_2q_idx))

        # Readout error
        fid_readout_idx = 1.0 - target['measure'][(path[idx],)].error
        # fidelity_readout *= fid_readout_idx
        fidelity_readout = min(fidelity_readout, fid_readout_idx)
        list_fidelities_readout.append((path[idx], path[idx + 1], fid_readout_idx))


    if verbose:
        print("============")
        # print(two_qubit_fidelity)
        print(list_fidelities_2q)
        print(list_fidelities_readout)
    
    return (fidelity_2q, fidelity_readout)


def evaluate_2_loop_fidelity(subsets, subset_scores, backend, metric_eval = evaluate_fidelity, verbose=False, intersection_size = 3):
    coupling_map = CouplingMap(backend.coupling_map)
    out_subsets = []
    out_subset_scores = []
    for i1, (subset_1, score_1) in enumerate(zip(subsets, subset_scores)):
        for i2, (subset_2, score_2) in enumerate(zip(subsets, subset_scores)):
            if i1>i2:
                continue

            subset_inter = np.intersect1d(subset_1, subset_2)
            # subset_inter = np.array(sorted(set(subset_1[:-1:]) & set(subset_2[:-1:]), key = subset_1.index))

            if len(np.intersect1d(subset_1, subset_2)) == intersection_size:
                subset_union = np.union1d(subset_1, subset_2)

                # score_1     = metric_eval(list(subset_1)    , backend=backend, edges=coupling_map.get_edges())
                # score_2     = metric_eval(list(subset_2)    , backend=backend, edges=coupling_map.get_edges())
                score_inter = metric_eval(list(subset_inter), backend=backend, edges=coupling_map.get_edges())


                total_score = np.array(score_1) * np.array(score_2) * np.array(score_inter) ** (-1) if not np.any(np.isclose(np.array(score_inter), np.zeros_like(score_inter))) else np.zeros_like(score_inter)
                # print(np.array(score_1), np.array(score_2), subset_1, subset_2)
                if len(total_score.shape)>0:
                    # print(total_score)
                    total_score = tuple(total_score)

                out_subsets.append(subset_union)
                out_subset_scores.append(total_score)

    order = argsort(out_subset_scores)[::-1]
    if verbose:
        print("ALL SCORES")
        for index in order:
            print(f"{out_subset_scores[index]}", out_subsets[index])


    return np.array(out_subsets)[order, :], np.array(out_subset_scores)[order]


def evaluate_4_loop_fidelity(subsets, subset_scores, backend, metric_eval = evaluate_fidelity, verbose=False, intersection_size = 3):
    coupling_map = CouplingMap(backend.coupling_map)
    out_subsets = []
    out_subset_scores = []
    for i1, (subset_1, score_1) in enumerate(zip(subsets, subset_scores)):
        for i2, (subset_2, score_2) in enumerate(zip(subsets, subset_scores)):
            if i1>i2:
                continue

            subset_inter = np.intersect1d(subset_1, subset_2)
            # subset_inter = np.array(sorted(set(subset_1[:-1:]) & set(subset_2[:-1:]), key = subset_1.index))

            if len(np.intersect1d(subset_1, subset_2)) == intersection_size:
                subset_union = np.union1d(subset_1, subset_2)

                # score_1     = metric_eval(list(subset_1)    , backend=backend, edges=coupling_map.get_edges())
                # score_2     = metric_eval(list(subset_2)    , backend=backend, edges=coupling_map.get_edges())
                # score_inter = metric_eval(list(subset_inter), backend=backend, edges=coupling_map.get_edges())

                # total_score = np.array(score_1) * np.array(score_2) * np.array(score_inter) ** (-1) if not np.any(np.isclose(np.array(score_inter), np.zeros_like(score_inter))) else np.zeros_like(score_inter)
                # print(np.array(score_1), np.array(score_2), subset_1, subset_2)
                
                # total_score = np.multiply(score_1, score_2)
                total_score = np.multiply(score_1, score_2)

                if len(total_score.shape)>0:
                    total_score = [score_1[0] * score_2[0], min(score_1[1], score_2[1])]
                    # print(total_score)
                    total_score = tuple(total_score)
                # print(total_score)

                out_subsets.append(subset_union)
                out_subset_scores.append(total_score)

    order = argsort(out_subset_scores)[::-1]
    if verbose:
        print("ALL SCORES")
        for index in order:
            print(f"{out_subset_scores[index]}", out_subsets[index])


    return np.array(out_subsets)[order, :], np.array(out_subset_scores)[order]



def evaluate_subgraph(backend: Backend, subgraph_edges: rx.EdgeList, verbose: bool=False) -> tuple[dict, dict]:
    """Evaluates fidelity on a given list of qubits based on the two-qubit gate error
    for a specific backend.

    Returns:
       subgraph two_qubit_error and readout_error.
    """

    two_qubit_fidelity = {}
    readout_fidelity = {}

    target = backend.target
    gate_name = list(set(TWO_Q_GATES).intersection(backend.operation_names))[0]

    # TWO QUBIT ERRORS
    for edge in subgraph_edges:
        try:
            cx_error = target[gate_name][edge].error
        except:  # pylint: disable=bare-except
            cx_error = target[gate_name][edge[::-1]].error

        two_qubit_fidelity[tuple(sorted(edge))] = 1 - cx_error

    # SINGLE QUBIT READOUT ERRORS
    subgraph_indices = np.unique(np.array(subgraph_edges, dtype=int))

    for index in subgraph_indices:
        fid_readout_idx = 1.0 - target['measure'][(index,)].error
        readout_fidelity[int(index)] = fid_readout_idx
    
    return two_qubit_fidelity, readout_fidelity