"""
Azure Quantum workspace configuration.

Set environment variables or edit the defaults below.
"""
import os


# Azure Quantum workspace coordinates
AZURE_QUANTUM_RESOURCE_ID = os.getenv(
    "AZURE_QUANTUM_RESOURCE_ID",
    # Replace with your actual resource ID:
    "/subscriptions/<subscription-id>/resourceGroups/<resource-group>"
    "/providers/Microsoft.Quantum/Workspaces/<workspace-name>",
)

AZURE_QUANTUM_LOCATION = os.getenv("AZURE_QUANTUM_LOCATION", "eastus")

# Quantinuum targets available on Azure Quantum
TARGETS = {
    "quantinuum": "quantinuum.sim.h1-1sc",       # Syntax checker (free)
    "quantinuum-emulator": "quantinuum.sim.h1-1e", # Emulator (credits)
    "quantinuum-hw": "quantinuum.qpu.h1-1",       # Real H1 QPU
}

DEFAULT_BACKEND = "local"  # "local" | "quantinuum" | "quantinuum-emulator" | "quantinuum-hw"
