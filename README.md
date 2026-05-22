# QAOA Medical Diagnosis

A proof-of-concept that encodes a patient-diagnosis problem as a QUBO (Quadratic Unconstrained Binary Optimization) and solves it with QAOA (Quantum Approximate Optimization Algorithm) to find the most likely combination of illnesses given a patient's traits and symptoms.

> **Disclaimer:** All medical data in this project is **illustrative only**. The weight matrices are synthetic and do **not** represent real clinical knowledge. This PoC demonstrates the QUBO encoding technique, not medical advice.

## Quantum Value-Add

QAOA explores an exponential space of illness combinations via quantum superposition to find the subset that best explains the observed patient profile. With *M* illness categories there are 2^M possible diagnosis combinations — exactly the kind of combinatorial search where quantum approaches offer a structural advantage as qubit counts grow.

## Project Structure

| File | Description |
|---|---|
| `diagnosis_qaoa.py` | Core QAOA solver — 5 illnesses, 10 features (4 traits + 6 symptoms) |
| `diagnosis_qaoa_extended.py` | Extended solver — more illnesses, 30 features (12 traits + 18 symptoms) |
| `poc_4_gui.py` | Tkinter GUI for interactive patient profile input and diagnosis |
| `requirements.txt` | Python dependencies |

## Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### Usage

**CLI (local simulator):**

```bash
python diagnosis_qaoa.py
```

**CLI (Quantinuum via Azure Quantum):**

```bash
python diagnosis_qaoa.py --backend quantinuum
```

**GUI:**

```bash
python poc_4_gui.py
```

## How It Works

1. **Patient profile** — traits (blood type, BMI, age, blood pressure) and binary symptoms are combined into a feature vector.
2. **Compatibility scores** — a weight matrix maps each feature to each illness category, producing a score per illness.
3. **QUBO formulation** — the diagnosis selection problem (pick at most *D* illnesses that best explain the patient) is cast as a QUBO with a budget penalty.
4. **QUBO → Ising** — the QUBO is converted to an Ising Hamiltonian suitable for QAOA.
5. **QAOA optimization** — Qiskit's QAOA minimises the Hamiltonian to find the optimal diagnosis combination.

## Dependencies

- [Qiskit](https://qiskit.org/) (core, Aer, algorithms, optimization)
- [Azure Quantum](https://learn.microsoft.com/azure/quantum/) (optional, for Quantinuum backend)
- NumPy, SciPy, scikit-learn, Matplotlib

