## Introduction

The goal of ModelForge's NNP initiative is to streamline computational chemistry research by providing out-of-the-box neural network potential (NNP) implementations. By doing so, we enable researchers to bypass the resource-intensive step of training NNPs from scratch, allowing them to focus directly on their specific research questions.

### Key Features
Pre-trained NNP Models: We provide ready-to-use NNP models that can be quickly integrated into research workflows.
Neural Network Implementation: We offer neural network implementations optimized for training speed and inference performance.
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

### Input preparation

Many neural networks represent a batch of input data as $N\*M\*3$ tensors --- $N$ systems (typically molecules) with $M$ atoms and the 3 cartesian coordinates for each atom. A similar structure represents the atomic species; in that case, an $N\*M\*1$ tensor is used ($N$ systems, $M$ atoms, and 1 dimension for the atomic number.
A given batch size (e.g., 64) and the maximum number of atoms in any dataset system (e.g., 250) results in a $64\*250\*3$ tensor for **all** batches.
Since the number of atoms $N$ is typically not constant across the different systems (molecules), the $N\*M\*3$ tensor is padded with default values.
In this package, we have decided against such an approach because allocating tensors with default values is inefficient, and correct masking of the padded values can become nontrivial.
The coordinate/species tensor in `modelforge` for a single batch with $M$ molecules has shape (N\*M, 3) and, respectively, ($N\*M$, 1).   
    

### Module organization

The input for each Neural Network Potential is either the `NNPInput` data class or a NamedTuple (which can be generated from the data class). The data class takes as necessary input the following parameters:
```
    atomic_numbers: torch.Tensor
    positions: Union[torch.Tensor, Quantity]
    atomic_subsystem_indices: torch.Tensor
    total_charge: torch.Tensor
```
The data class converts positions to the correct units and provides input dimension and validation checks.

Each neural network consists of a `Model` wrapper class containing the input preparation module and the core class, which differs depending on the requested neural network potential. The input is atomic_numbers (Z), positions ($\vec{R}$), and the total charge of the system (q).

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/6bb89df5-6ffd-45d2-a565-640553a00e74" width="400" height="300">
</p>


For a generic NNP the Model class an its forward function look as follows:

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

The `InputPreparation` module calculates the neighbor list indices for each atom within a given cutoff (ij), pairwise displacement vectors between neighbors $\vec{f_{ij}}$, and distances $d_{ij}$. This is then passed to the core model, which operates **only** on pairwise distances and displacement vectors, not on cartesian coordinates.  

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/bcb7a74a-e480-4078-adb6-c459e77ec0ca" width="400" height="300">
</p>


The core module contains all the relevant pieces that define a neural network potential. We follow the convention to separate the module in a `RepresentationModule` and an `InteracitonModule`. The `RepresentationModule` implements the model-specific environment representation (e.g., atom centered symmetry functions) and the `InteractionModule` implements the model-specific architecture to learn the relevant information on this representation. The output of the `InteractionModule` are atomic property predictions ($y_i$), which can either be directly used for training or passed to the `ReadoutModule` which aggregates them to molecular predictions ($y$). 
Depending on the use case we can introduce atom-specific or system/molecular-specific priors (e.g., Coulomb potential, self-energies, soft-cores).

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/867c0fb4-d782-4cda-a02f-731463674096" width="400" height="500">
</p>

## Priors

### Atom-specific priors

These are modifications done on the atomic energies, which include:

## Neural Network Potentials

### SAKE

### SchNet
One of the earliest 2nd generation deep neural networks, `SchNet,` includes many ideas that are still relevant. The network is based on pairwise distances and is invariant under the Euclidean group. The `SchNet` architecture uses a learnable atom embedding for each atom based on its atomic number $Z$. Interactions are modeled using a continuous-filter convolution layer that takes the radial basis functions (`f_ij`) as input to learn, and atomic energies are predicted. The network can be classified as a graph neural network using learned embeddings and message passing to model atom interactions based on interatomic distances.

The architecture of the neural network is visualized below. The visualization follows the abstraction and separation of the implementation in modelforge.     

<p align="center">
 <img src="https://github.com/choderalab/modelforge/assets/31651017/36b23e4a-2833-4e69-96ba-e317c18034e0" width="700" height="500">
</p>

Conceptionally, the neural network continuously updates the embedding of the atomic numbers of the system $(x^l_{1}, ..., x^l_{n})$ using the information about the atomic environment provided by the chosen representation (radial symmetry function).
To obtain an environment-dependent representation $(v^l_{1}, ..., v^l_{n})$, the following steps are performed in the interaction module (input are radial basis functions: $f_ij$):
1. pass the radial basis functions ($f_{ij}$) through a linear layer to obtain the filter $W^l$
2. to obtain the new atom wise representation $x_{i}$ in layer $l$ the representation is updated with $x_{i}^{l+1} = (X^{l+1} *W^{l})_{i}$ 
3. After $l$ calls to the Interaction module, the atomic properties are then pooled and summed in the Output module 

Further details are given in the publication: Schütt, K. T., H. E. Sauceda, P. J. Kindermans, A. Tkatchenko, and K. R. Müller. 2018. “SchNet - A Deep Learning Architecture for Molecules and Materials.” The Journal of Chemical Physics 148 (24): 241722.

### PaiNN

The network can be classified as an (under the orthogonal group) equivariant graph neural network using learned embeddings and message passing to model atom interactions based on interatomic distances. It uses equivariant interactions in cartesian space to construct its messages.

Generally speaking, a message-passing neural network models particles or atoms as nodes and models the interaction along edges as the repeated exchange of messages followed by an update of the node features (state).
Typically, a node ($i$) is fully connected within a local neighborhood $N(i) = { j | ||\vec{r_ij}|| < r_{\text{cut}} }$.

To define a message-passing neural network, it is helpful to first look at how a node state $s_i$ is updated using a message $m_i$.

$$ m_{i}^{t+1} = \sum_{k\in N(i)} M_{t}(s_{i}^{t},\vec{v_{j}^{t}},\vec{v_{i}^{t},s_{j}^{t}},\vec{r_{i,j}}) $$

$$ s_{i}^{t+1} = U_{t}(s_{i}^{t}, m_{i}^{t+1}) $$

The message at time $t$ consists of a scalar $\Delta s_i^m$ and equivariant vector contribution $\Delta \vec{v}^m_i$.
The residual scalar message function has the same for as SchNet, using a feature-wise, continuous filter convolution:

$$ \Delta s_i^m = (\phi_s(s) * W_s)_i = \sum_j \phi_s(s_j) \odot W_s(||\vec{r}_ij||) $$



For further detail, see Schütt, Kristof T., Sch¨ Schütt, Oliver T. Unke, and Michael Gastegger. 2021. “Equivariant Message Passing for the Prediction of Tensorial Properties and Molecular Spectra.”

### ANI2x
### PhysNet
Unke, Oliver T., and Markus Meuwly. 2019. “PhysNet: A Neural Network for Predicting Energies, Forces, Dipole Moments and Partial Charges.” https://doi.org/10.1021/acs.jctc.9b00181.

PhysNet is a 3rd generation deep neural network potential designed to predict energies, forces and dipole moments.
It represents its environment using atom-centered symmetry functions and models atom interaction with message-passing and learnable attention masks. 