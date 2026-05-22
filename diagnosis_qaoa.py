"""
PoC 4 — Medical Diagnosis Classification with QAOA

Encodes a patient-diagnosis problem as a QUBO and solves it with QAOA
to find the most likely combination of illnesses given a patient's
traits (blood group, BMI, age, blood pressure) and symptoms.

Quantum value-add:
  QAOA explores an exponential space of illness combinations via quantum
  superposition to find the subset that best explains the observed
  patient profile.  With M illness categories, there are 2^M possible
  diagnosis combinations — exactly the kind of combinatorial search
  where quantum approaches offer a structural advantage as qubit counts
  grow.

DISCLAIMER:
  All medical data in this file is ILLUSTRATIVE ONLY.  The weight
  matrices are synthetic and do NOT represent real clinical knowledge.
  This PoC demonstrates the QUBO encoding technique, not medical advice.

Usage:
  python poc_4_diagnosis_qaoa.py                      # local simulator
  python poc_4_diagnosis_qaoa.py --backend quantinuum  # Quantinuum via Azure
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from utils.azure_backend import parse_backend_args

# ──────────────────────────────────────────────────────────────────────
# Problem data: patient traits, symptoms, and illness categories
# ──────────────────────────────────────────────────────────────────────

# --- Traits (continuous, normalised to [0, 1]) ---
TRAIT_NAMES = [
    "Blood Type",   # 0=O, 0.33=A, 0.67=B, 1.0=AB
    "BMI",           # normalised: (BMI - 15) / 25
    "Age",           # normalised: age / 100
    "Blood Pressure",# normalised: (systolic - 80) / 120
]

# --- Symptoms (binary: 0 = absent, 1 = present) ---
SYMPTOM_NAMES = [
    "Fever",
    "Fatigue",
    "Chest Pain",
    "Shortness of Breath",
    "Headache",
    "Nausea",
]

NUM_TRAITS = len(TRAIT_NAMES)
NUM_SYMPTOMS = len(SYMPTOM_NAMES)
NUM_FEATURES = NUM_TRAITS + NUM_SYMPTOMS  # 10

# --- Illness categories ---
ILLNESS_NAMES = [
    "Cardiovascular Disease",
    "Respiratory Infection",
    "Metabolic Syndrome",
    "Migraine",
    "Gastroenteritis",
]
M = len(ILLNESS_NAMES)  # 5 illnesses = 5 qubits

# --- Patient profile (the case to diagnose) ---
#                       BloodType  BMI    Age   BP
PATIENT_TRAITS = np.array([0.33,  0.72,  0.55, 0.75])  # Type A, BMI 33, age 55, BP 170

#                         Fever  Fatigue  Chest  SOB  Headache  Nausea
PATIENT_SYMPTOMS = np.array([0,    1,       1,    1,     0,       0])

# Full patient feature vector  p ∈ ℝ^10
PATIENT_PROFILE = np.concatenate([PATIENT_TRAITS, PATIENT_SYMPTOMS])


# ── Weight matrix W  (M × F):  how each feature contributes to each illness ──
#
# W[k, f] > 0  means feature f is a *positive indicator* for illness k
# W[k, f] < 0  means feature f is *protective* against illness k
# W[k, f] ≈ 0  means feature f is irrelevant to illness k
#
# Rows: illnesses, Columns: [Blood Type, BMI, Age, BP, Fever, Fatigue,
#                             Chest Pain, SOB, Headache, Nausea]
#
# These weights are ILLUSTRATIVE — they are synthetic values chosen to
# produce a sensible demo, not real clinical coefficients.

WEIGHT_MATRIX = np.array([
    # Cardiovascular Disease: high BMI, age, BP matter; chest pain, SOB
    [0.0,  0.8,  0.6,  0.9,   0.1,  0.3,  0.9,  0.7,  0.1,  0.1],

    # Respiratory Infection: fever, SOB, fatigue; less about traits
    [0.0,  0.0,  0.1,  0.0,   0.9,  0.6,  0.1,  0.8,  0.2,  0.2],

    # Metabolic Syndrome: BMI, BP, age dominate; fatigue secondary
    [0.1,  0.9,  0.5,  0.7,   0.0,  0.5,  0.2,  0.2,  0.1,  0.1],

    # Migraine: headache is key; nausea, fatigue secondary
    [0.0,  0.1,  0.2,  0.3,   0.1,  0.4,  0.0,  0.0,  0.9,  0.5],

    # Gastroenteritis: fever, nausea dominate; fatigue secondary
    [0.0,  0.0,  0.0,  0.0,   0.7,  0.4,  0.0,  0.0,  0.1,  0.9],
])

# ── Illness interaction matrix J  (M × M, symmetric) ──
#
# J[k,l] > 0   →  illnesses k and l are mutually exclusive (penalty)
# J[k,l] < 0   →  illnesses k and l commonly co-occur (reward)
# J[k,l] = 0   →  independent
#
# Example: Cardiovascular & Metabolic Syndrome often co-occur (negative J),
# while Respiratory Infection & Migraine are roughly independent (zero J).

INTERACTION_MATRIX = np.array([
    # CVD    Resp    MetS    Migr    Gast
    [ 0.0,   0.0,  -0.5,    0.0,    0.0],   # CVD
    [ 0.0,   0.0,   0.0,    0.0,    0.3],   # Resp (mild exclusion w/ Gast)
    [-0.5,   0.0,   0.0,    0.0,    0.0],   # MetS (co-occurs w/ CVD)
    [ 0.0,   0.0,   0.0,    0.0,    0.0],   # Migraine
    [ 0.0,   0.3,   0.0,    0.0,    0.0],   # Gast
])

# Diagnosis budget: select at most D illnesses
D = 2
BUDGET_PENALTY = 10.0   # must be >> max compatibility score


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  CORE DERIVATION:  Problem → Combinatorial → QUBO → Ising         ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# STEP 1 — PROBLEM STATEMENT
#   Given a patient with:
#     • trait vector        t ∈ ℝ^T       (T continuous trait values)
#     • symptom vector      s ∈ {0,1}^S   (S binary symptom indicators)
#   and M possible illness categories, each with:
#     • feature weight row  w_k ∈ ℝ^{T+S} (contribution of each feature
#                                           toward illness k)
#     • pairwise interaction  J_{kl}       (co-occurrence / exclusion)
#   find the set of at most D illnesses that BEST explains the observed
#   patient profile.
#
# STEP 2 — COMBINATORIAL (BINARY) FORMULATION
#   Decision variables:
#       x_k ∈ {0, 1}    k = 1..M
#       x_k = 1  means "illness k is part of the diagnosis"
#
#   Compatibility score for illness k given the patient profile p:
#       c_k  =  w_k · p  =  Σ_f  W[k,f] · p_f
#
#   This dot product combines all trait contributions (weighted by how
#   relevant each trait is for illness k) with all symptom contributions
#   into a single scalar score.
#
#   Objective (maximise total compatibility → minimise negative):
#       H_obj  =  - Σ_k  c_k · x_k
#                 + Σ_{k<l}  J_{kl} · x_k · x_l
#
#   The linear term selects high-scoring illnesses; the quadratic term
#   penalises mutually exclusive pairs and rewards co-occurring pairs.
#
#   Constraint (budget — diagnose at most D illnesses):
#       Σ_k x_k  =  D
#
# STEP 3 — QUBO
#   Absorb the budget constraint as a penalty:
#
#       H_QUBO  =  H_obj  +  P · (Σ_k x_k − D)²
#
#   Expand the penalty  (Σ x_k − D)²:
#       = Σ_k x_k²  +  2 Σ_{k<l} x_k·x_l  −  2D Σ_k x_k  +  D²
#   Since x_k² = x_k:
#       = (1 − 2D) Σ_k x_k  +  2 Σ_{k<l} x_k·x_l  +  D²
#
#   Combining with H_obj, the QUBO matrix Q has:
#
#       Q[k,k]  =  −c_k  +  P · (1 − 2D)              (diagonal)
#       Q[k,l]  =  J[k,l]  +  2P                       (k ≠ l, upper triangle)
#
#   The D² constant offset doesn't affect optimisation.
#
# STEP 4 — QUBO → ISING
#   Substitute  x_k = (1 − Z_k) / 2  where Z_k ∈ {−1,+1}:
#
#       x_k · x_l  =  (1 − Z_k)(1 − Z_l) / 4
#                   =  (1 − Z_k − Z_l + Z_k Z_l) / 4
#
#   Collecting terms gives the Ising Hamiltonian:
#       H_Ising  =  Σ_k h_k·Z_k  +  Σ_{k<l} J'_{kl}·Z_k·Z_l  +  offset
#
#   This is the operator that QAOA minimises on the quantum processor.
#
# ──────────────────────────────────────────────────────────────────────

NUM_QUBITS = M   # one qubit per illness category


def compute_compatibility_scores(
    profile: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    Compute compatibility score c_k for each illness k.

    c_k = Σ_f W[k,f] · p_f

    Returns array of shape (M,).
    """
    return W @ profile


def build_qubo(scores: np.ndarray) -> np.ndarray:
    """
    Build the QUBO matrix Q  (M×M) for diagnosis selection.

    Q[k,k] = −c_k + P·(1−2D)
    Q[k,l] = J[k,l] + 2P          (k < l)

    See STEP 3 derivation above.
    """
    Q = np.zeros((M, M))

    # ── H_obj: negative compatibility (we minimise, so negate scores) ──
    for k in range(M):
        Q[k, k] = -scores[k]

    # ── H_interact: pairwise illness interactions ──
    for k in range(M):
        for l in range(k + 1, M):
            Q[k, l] += INTERACTION_MATRIX[k, l]

    # ── Budget penalty: P · (Σ x_k − D)² ──
    for k in range(M):
        Q[k, k] += BUDGET_PENALTY * (1 - 2 * D)
        for l in range(k + 1, M):
            Q[k, l] += 2 * BUDGET_PENALTY

    return Q


def qubo_to_ising(Q: np.ndarray):
    """
    Convert QUBO matrix to SparsePauliOp Ising Hamiltonian.

    Uses  x_k = (1 − Z_k)/2.  See PoC 1 for the full expansion.
    """
    n = Q.shape[0]
    pauli_list = []
    offset = 0.0

    for i in range(n):
        for j in range(i, n):
            coeff = Q[i, j] if i == j else (Q[i, j] + Q[j, i])
            if abs(coeff) < 1e-10:
                continue
            if i == j:
                offset += coeff / 2.0
                label = ["I"] * n
                label[n - 1 - i] = "Z"
                pauli_list.append(("".join(label), -coeff / 2.0))
            else:
                offset += coeff / 4.0
                # -coeff/4 * Z_i
                label_i = ["I"] * n
                label_i[n - 1 - i] = "Z"
                pauli_list.append(("".join(label_i), -coeff / 4.0))
                # -coeff/4 * Z_j
                label_j = ["I"] * n
                label_j[n - 1 - j] = "Z"
                pauli_list.append(("".join(label_j), -coeff / 4.0))
                # +coeff/4 * Z_i Z_j
                label_ij = ["I"] * n
                label_ij[n - 1 - i] = "Z"
                label_ij[n - 1 - j] = "Z"
                pauli_list.append(("".join(label_ij), coeff / 4.0))

    hamiltonian = SparsePauliOp.from_list(pauli_list).simplify()
    return hamiltonian, offset


def decode_diagnosis(bitstring: str) -> list[str]:
    """Map a bitstring to selected illness categories."""
    return [ILLNESS_NAMES[i] for i, b in enumerate(bitstring) if b == "1"]


def diagnosis_score(bitstring: str, scores: np.ndarray) -> float:
    """Compute the raw objective (neg. compatibility + interactions) for a selection."""
    x = np.array([int(b) for b in bitstring], dtype=float)
    # Compatibility
    obj = -scores @ x
    # Interactions
    for k in range(M):
        for l in range(k + 1, M):
            obj += INTERACTION_MATRIX[k, l] * x[k] * x[l]
    return obj


def main():
    print('a')
    from qiskit_algorithms.utils import algorithm_globals
    print('b')
    args = parse_backend_args("PoC 4: Medical Diagnosis with QAOA")
    algorithm_globals.random_seed = 33
    print('c')
    print("=" * 64)
    print("  PoC 4 — Medical Diagnosis Classification with QAOA")
    print("=" * 64)
    print()
    print("  Patient profile:")
    for i, name in enumerate(TRAIT_NAMES):
        print(f"    {name:20s} = {PATIENT_TRAITS[i]:.2f}")
    for i, name in enumerate(SYMPTOM_NAMES):
        label = "YES" if PATIENT_SYMPTOMS[i] else "no"
        print(f"    {name:20s} = {label}")
    print()

    # Compute compatibility scores
    scores = compute_compatibility_scores(PATIENT_PROFILE, WEIGHT_MATRIX)
    print("  Compatibility scores  c_k = W · p :")
    for k in range(M):
        print(f"    {ILLNESS_NAMES[k]:30s}  c = {scores[k]:.3f}")
    print()

    # Build QUBO & convert to Ising
    Q = build_qubo(scores)
    hamiltonian, offset = qubo_to_ising(Q)
    print(f"  Illness categories (qubits) : {M}")
    print(f"  Diagnosis budget D          : {D}")
    print(f"  Ising Hamiltonian terms     : {len(hamiltonian)}")
    print(f"  Offset                      : {offset:.4f}")
    print()

    # Lazy-import heavy Qiskit modules (avoids ~5s delay on module load)
    from qiskit_algorithms.minimum_eigensolvers import QAOA
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit.primitives import StatevectorSampler as Sampler
    
    # Solve with QAOA
    print("  Running QAOA (p=2, COBYLA, max 300 iters) …")
    sampler = Sampler()
    qaoa = QAOA(
        sampler=sampler,
        optimizer=COBYLA(maxiter=300),
        reps=2,
    )
    result = qaoa.compute_minimum_eigenvalue(hamiltonian)

    # Qiskit returns bitstrings in little-endian order (rightmost = qubit 0).
    # Reverse to big-endian so bitstring[k] corresponds to illness k.
    best_bitstring = result.best_measurement["bitstring"][::-1]
    best_value = result.best_measurement["value"] + offset
    print(f"  Best eigenvalue : {result.eigenvalue.real + offset:.4f}")
    print(f"  Best bitstring  : {best_bitstring}")
    print()

    # Decode
    selected = decode_diagnosis(best_bitstring)
    if not selected:
        print("  ⚠  Empty diagnosis — try increasing QAOA depth (reps).")
    else:
        print(f"  ✓ QAOA diagnosis ({len(selected)} illness(es)):")
        for illness in selected:
            idx = ILLNESS_NAMES.index(illness)
            print(f"      • {illness}  (score {scores[idx]:.3f})")

    # ── Brute-force comparison (tiny problem: 2^5 = 32 combinations) ──
    print()
    print(f"  ── All D={D} diagnosis sets (brute force) ──")
    from itertools import combinations
    best_obj = float("inf")
    best_combo = None
    for combo in combinations(range(M), D):
        bs = ["0"] * M
        for k in combo:
            bs[k] = "1"
        bs_str = "".join(bs)
        obj = diagnosis_score(bs_str, scores)
        names = [ILLNESS_NAMES[k] for k in combo]
        marker = ""
        if obj < best_obj:
            best_obj = obj
            best_combo = names
            marker = "  ◀ best"
        score_parts = [f"{scores[k]:.2f}" for k in combo]
        print(f"    {str(names):62s}  obj={obj:+.3f}{marker}")

    print()
    print(f"  ✓ Optimal diagnosis: {best_combo}")
    for illness in best_combo:
        idx = ILLNESS_NAMES.index(illness)
        print(f"      • {illness}  (score {scores[idx]:.3f})")

    # ── Probability-style ranking ──
    print()
    print("  ── Illness likelihood ranking (softmax over scores) ──")
    exp_scores = np.exp(scores - np.max(scores))  # numerical stability
    probs = exp_scores / exp_scores.sum()
    order = np.argsort(-probs)
    for rank, k in enumerate(order, 1):
        bar = "█" * int(probs[k] * 40)
        print(f"    {rank}. {ILLNESS_NAMES[k]:30s} {probs[k]:5.1%}  {bar}")

    print()
    print("  Done.")


if __name__ == "__main__":
    main()
