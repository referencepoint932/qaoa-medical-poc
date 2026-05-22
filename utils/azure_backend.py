"""
Backend selection helper.

Provides a unified way to get a Qiskit backend — either a local Aer simulator
or a Quantinuum target on Azure Quantum.
"""
import argparse
import sys

def parse_backend_args(description: str = "Quantum PoC") -> argparse.Namespace:
    """Parse --backend CLI argument."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--backend",
        choices=["local", "quantinuum", "quantinuum-emulator", "quantinuum-hw"],
        default="local",
        help="Execution backend (default: local Aer simulator)",
    )
    parser.add_argument(
        "--shots", type=int, default=1024,
        help="Number of measurement shots (default: 1024)",
    )
    return parser.parse_args()


def get_backend(backend_name: str = "local"):
    """
    Return a Qiskit-compatible backend.

    - 'local': Aer statevector/qasm simulator (no Azure needed)
    - 'quantinuum*': Azure Quantum → Quantinuum target
    """
    if backend_name == "local":
        from qiskit_aer import AerSimulator
        return AerSimulator()

    # Azure Quantum path
    from azure.quantum.qiskit import AzureQuantumProvider
    from config import AZURE_QUANTUM_RESOURCE_ID, AZURE_QUANTUM_LOCATION, TARGETS

    if "<subscription-id>" in AZURE_QUANTUM_RESOURCE_ID:
        print(
            "ERROR: Set AZURE_QUANTUM_RESOURCE_ID env var or edit config.py "
            "with your Azure Quantum workspace details.",
            file=sys.stderr,
        )
        sys.exit(1)

    provider = AzureQuantumProvider(
        resource_id=AZURE_QUANTUM_RESOURCE_ID,
        location=AZURE_QUANTUM_LOCATION,
    )

    target_id = TARGETS.get(backend_name)
    if not target_id:
        print(f"ERROR: Unknown backend '{backend_name}'", file=sys.stderr)
        sys.exit(1)

    print(f"→ Using Azure Quantum target: {target_id}")
    return provider.get_backend(target_id)
