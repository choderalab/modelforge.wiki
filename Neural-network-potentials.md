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

Each neural network consists of a `Model` wrapper class containing the input preparation module and the core class, which differs depending on the requested neural network potential.
<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/6bb89df5-6ffd-45d2-a565-640553a00e74" width="400" height="300">
</p>


For a generic NNP this looks follows:

```
class Model(torch.nn.Module):
    def __init__(self, cutoff, nnp_parameter):
        self.input_preparation = InputPreparation(cutoff) # contains input checks and neighborlist
        self.core_model = CoreModel(nnp_parameter) # the actual neural network, taking as input the output of the pairlist
    
    def forward(self, nnp_input):
        position = nnp_input.position # nnp_input contains positions, species, charge
        pairlist_output = self.input_preparation(position) # pairlist_output contains d_ij, r_ij and pair indices
        return self.core_model(nnp_input, pairlist_output)
```

The input preparation module calculates the neighbor list indices for each atom within a given cutoff (`ij`), pairwise displacement vectors between neighbors $\vec{f_{ij}}$, and distances $d_{ij}$. This is then passed to the core model.  

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/bcb7a74a-e480-4078-adb6-c459e77ec0ca" width="400" height="300">
</p>


The core module contains all the relevant pieces to learn the mapping from the atomic environment (in the form of the neighborlist indices, distances and displacement vectors as well as elements and molecular total charges) to a per atom property `y_i` or per molecule property `y` contained in the training set, 

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/867c0fb4-d782-4cda-a02f-731463674096" width="400" height="500">
</p>

