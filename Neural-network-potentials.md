### Introduction

The goal of ModelForge's NNP initiative is to streamline computational chemistry research by providing out-of-the-box neural network potential (NNP) implementations. By doing so, we enable researchers to bypass the resource-intensive step of training NNPs from scratch, allowing them to focus directly on their specific research questions.

### Key Features:
Pre-trained NNP Models: We provide ready-to-use NNP models that can be quickly integrated into research workflows.
Neural Network Implementation: We offer implementations of neural networks optimized for both training speed and inference performance.
Systematic Improvement: The NNPs are designed for easy retraining, providing a clear path to systematic enhancements.
Simplicity: The models are selected for their straightforward implementation, facilitating ease of use and modification.
Initial Selection of NNPs:
We have curated a selection of NNPs that excel in key areas such as inference speed, training efficiency, and the potential for systematic refinement:

- SchNET: Known for its accuracy and adaptability to various systems.
- PaiNN: Stands out for its ability to incorporate directionality in molecular representations.
- TensorNet: A model that emphasizes efficient tensor operations for faster computation.
- SAKE: Distinguished by its kernel-based approach to handling atomic environments.
- PhysNet: Third generation neural network potential with long range electrostatics.
- ANI2x: All-time classic known for its speed.


### Units
All public-facing classes and methods expect units attached to all passed values. Internally, `modelforge` operates in the `openMM` unit system: distances are in nanometers, energies in kJ/mol, and temperature in Kelvin.

Method calls often allow PyTorch tensors without units as input. These tensors are expected to be already converted to the unit system.
All values that are outputs of public or private methods/classes will either have attached units or be in the unit system.


### Module Organization:

The input for each Neural Network Potential is either the `NNPInput` data class or a NamedTuple (which can be generated from the data class). The data class takes as necessary input the following parameters:
```
    atomic_numbers: torch.Tensor
    positions: Union[torch.Tensor, Quantity]
    atomic_subsystem_indices: torch.Tensor
    total_charge: torch.Tensor
```
The data class converts positions to the correct units and provides input dimension and validation checks.

Each neural network potential is split into two parts: a wrapper class (e.g. SchNet) and a core class (e.g. SchNetCore, which inherits from the `BaseNeuralNetworkPotential` class (a PyTorch Module)). The wrapper class handles the initialization of the core class and implements the `forward` method. The core class is the actual neural network, which must be implemented to add a new neural network potential. For a generic NNP this looks follows:

```
class NNP(torch.nn.Module):
    def __init__(self, cutoff, nnp_parameter):
        self.input_preparation = InputPreparation(cutoff) # contains input checks and neighborlist
        self.core_model = CoreModel(nnp_parameter) # the actual neural network, taking as input the output of the pairlist
    
    def forward(self, nnp_input):
        position = nnp_input.position # nnp_input contains positions, species, charge
        pairlist_output = self.input_preparation(position) # pairlist_output contains d_ij, r_ij and pair indices
        return self.core_model(nnp_input, pairlist_output)
```


The wrapper module's role is to separate the neighbor list calculation from the core neural network operation. The wrapper module gets as input cartesian coordinates, and the core neural network module is provided with neighbor indices, wrapped distances, and displacement vectors.    
The wrapper module implements the following methods:
- Neighbor list module: a canonical neighbor list implementation used for all neural network potentials calculating indices of neighboring atoms within a cutoff, distances (`d_ij`), and displacement vectors (`r_ij`). The neighbor list handles the periodic boundary conditions and ensures that the distances adhere to the minimum image convention.
- calls the `forward` method of the core module in the wrapper `forward`

The core module implements representation and interaction calculation to obtain per-atom properties. It gets as input atom indices, total charge, and the output of the bond list (neighbor indices, distances, and displacement vectors). When converting neural network potentials to Jax, we only convert the core module and use the Jax neighbor list.

In addition to the actual neural network potential, the core module also has modules/methods to scale energies/forces and aggregate per-atom properties to per-molecule perotperties:
- The EnergyScaling module provides methods for pre/post-process energies, including calculating the self-energy, scaling, and normalizing of the energies. It takes the self-energies from the dataset or calculates these from it.
-  Readout module: performs aggregation of the per-atom-properties

 
