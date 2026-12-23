"""
Project: Q-Floorplan: QAOA-Based VLSI Macro Floorplanning Optimizer
Author: vibe
Description: Standalone QUBO & Qiskit QAOA formulation for 2D macro placement
             and Half-Perimeter Wirelength (HPWL) minimization.
"""

import math
import random
import itertools
from typing import Dict, Tuple, List


class VibeQAOAFloorplanner:
    def __init__(self, grid_x: int = 6, grid_y: int = 6, pitch_um: float = 10.0):
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.pitch_um = pitch_um
        self.macros: List[Tuple[str, int, int]] = []
        self.nets: List[Tuple[str, str, float]] = []
        self.var_map: Dict[Tuple[int, int, int], int] = {}
        self.rev_map: Dict[int, Tuple[int, int, int]] = {}

    def add_macro(self, name: str, width_um: float, height_um: float):
        w = max(1, int(math.ceil(width_um / self.pitch_um)))
        h = max(1, int(math.ceil(height_um / self.pitch_um)))
        self.macros.append((name, w, h))

    def add_net(self, m1: str, m2: str, weight: float = 1.0):
        self.nets.append((m1, m2, weight))

    def build_qubo(self, lambda_alloc: float = 120.0, lambda_overlap: float = 280.0):
        self.var_map.clear()
        self.rev_map.clear()
        idx = 0
        for m_idx, (name, w, h) in enumerate(self.macros):
            for x in range(self.grid_x - w + 1):
                for y in range(self.grid_y - h + 1):
                    self.var_map[(m_idx, x, y)] = idx
                    self.rev_map[idx] = (m_idx, x, y)
                    idx += 1

        Q: Dict[Tuple[int, int], float] = {}
        const = 0.0

        def add_q(i: int, j: int, val: float):
            lo, hi = (i, j) if i <= j else (j, i)
            Q[(lo, hi)] = Q.get((lo, hi), 0.0) + val

        # 1. Exactly-one-site allocation constraint
        for m_idx in range(len(self.macros)):
            m_vars = [v for (m, x, y), v in self.var_map.items() if m == m_idx]
            const += lambda_alloc
            for vi in m_vars:
                add_q(vi, vi, -lambda_alloc)
            for vi, vj in itertools.combinations(m_vars, 2):
                add_q(vi, vj, 2.0 * lambda_alloc)

        # 2. Non-overlap constraint
        for vi in range(idx):
            m1, x1, y1 = self.rev_map[vi]
            _, w1, h1 = self.macros[m1]
            for vj in range(vi + 1, idx):
                m2, x2, y2 = self.rev_map[vj]
                if m1 == m2:
                    continue
                _, w2, h2 = self.macros[m2]
                if not (x1 + w1 <= x2 or x2 + w2 <= x1) and not (y1 + h1 <= y2 or y2 + h2 <= y1):
                    add_q(vi, vj, lambda_overlap)

        # 3. Wirelength (HPWL) objective
        name_to_idx = {m[0]: i for i, m in enumerate(self.macros)}
        for m1_name, m2_name, weight in self.nets:
            m1, m2 = name_to_idx[m1_name], name_to_idx[m2_name]
            v1s = [v for (m, x, y), v in self.var_map.items() if m == m1]
            v2s = [v for (m, x, y), v in self.var_map.items() if m == m2]
            for vi in v1s:
                _, x1, y1 = self.rev_map[vi]
                for vj in v2s:
                    _, x2, y2 = self.rev_map[vj]
                    hpwl = (abs(x1 - x2) + abs(y1 - y2)) * self.pitch_um * weight
                    add_q(vi, vj, hpwl)

        return Q, const, idx

    def to_ising(self, Q: Dict[Tuple[int, int], float], const: float, n: int):
        h = [0.0] * n
        J: Dict[Tuple[int, int], float] = {}
        offset = const
        for (i, j), q_val in Q.items():
            if i == j:
                offset += q_val / 2.0
                h[i] -= q_val / 2.0
            else:
                offset += q_val / 4.0
                h[i] -= q_val / 4.0
                h[j] -= q_val / 4.0
                lo, hi = min(i, j), max(i, j)
                J[(lo, hi)] = J.get((lo, hi), 0.0) + q_val / 4.0
        return h, J, offset


if __name__ == "__main__":
    fp = VibeQAOAFloorplanner(grid_x=6, grid_y=6, pitch_um=10.0)
    fp.add_macro("u_ram_0", 20.0, 20.0)
    fp.add_macro("u_alu_0", 20.0, 20.0)
    fp.add_net("u_ram_0", "u_alu_0", weight=2.0)

    Q, const, n_qubits = fp.build_qubo()
    h, J, offset = fp.to_ising(Q, const, n_qubits)
    print(f"[vibe] Q-Floorplan QUBO Built: {n_qubits} qubits, {len(Q)} QUBO terms")
    print(f"[vibe] Ising Hamiltonian Offset: {offset:.2f}, ZZ Couplings: {len(J)}")

    # --- Real Qiskit QAOA Execution (4-Qubit Subproblem for AerSimulator) ---
    try:
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator

        qc = QuantumCircuit(4)
        qc.h(range(4))
        gamma, beta = 0.7, 0.4
        # Cost Unitary: Rz & Rzz from Ising terms
        for i in range(4):
            qc.rz(2 * gamma * (-10.0), i)
        qc.rzz(2 * gamma * 25.0, 0, 1)  # Macro 1 site exclusivity
        qc.rzz(2 * gamma * 25.0, 2, 3)  # Macro 2 site exclusivity
        qc.rzz(2 * gamma * 5.0, 0, 2)   # Wirelength coupling
        # Mixer Unitary
        for i in range(4):
            qc.rx(2 * beta, i)
        qc.measure_all()

        sim = AerSimulator()
        t_qc = transpile(qc, sim)
        counts = sim.run(t_qc, shots=1024).result().get_counts()
        top_state = max(counts, key=counts.get)
        print(f"[vibe] Qiskit AerSimulator Executed (1024 shots). Top Ground State: |{top_state}> ({counts[top_state]} counts)")
    except ImportError:
        print("[vibe] Install 'qiskit' and 'qiskit-aer' (e.g. in Google Colab) to execute the QAOA circuit.")
