### Introduction

The goal of ModelForge's NNP initiative is to streamline computational chemistry research by providing out-of-the-box neural network potential (NNP) implementations. By doing so, we enable researchers to bypass the resource-intensive step of training NNPs from scratch, allowing them to focus directly on their specific research questions.

### Key Features:
Pre-trained NNP Models: We provide ready-to-use NNP models that can be quickly integrated into research workflows.
Neural Network Implementation: We offer implementations of neural networks optimized for both training speed and inference performance.
Systematic Improvement: The NNPs are designed for easy retraining, providing a clear path to systematic enhancements.
Simplicity: The models are selected for their straightforward implementation, facilitating ease of use and modification.
Compatibility with Advanced Techniques: Models are chosen for their compatibility with methods such as the [local resampling trick](https://arxiv.org/abs/2305.05475), which can greatly improve efficiency.
Initial Selection of NNPs:
We have curated a selection of NNPs that excel in key areas such as inference speed, training efficiency, and the potential for systematic refinement:

SchNET: Known for its accuracy and adaptability to various systems.
PaiNN: Stands out for its ability to incorporate directionality in molecular representations.
TensorNet: A model that emphasizes efficient tensor operations for faster computation.
SAKE: Distinguished by its kernel-based approach to handling atomic environments.
AimNET2: The second iteration of AimNET, providing enhanced performance metrics.

### Module Organization:
The `modelforge.potential` module is meticulously organized to provide a seamless user experience. Below is an overview of the module's structure:


```python
modelforge
  potential/
    models.py
      PairList(nn.Module)
        # Defines a method to compute pair lists for non-bonded interactions.
      
      LightningModuleMixin(pl.LightningModule)
        # A mixin using PyTorch Lightning to facilitate training and optimization of any NNP.

      BaseNNP(nn.Module)
        # The foundational class for all NNPs within ModelForge.
        # Initialization requires an embedding function and a cutoff scheme.
        # The forward method takes a dictionary of torch.Tensors describing the system.

        # Parameters:
        # 'atomic_numbers': Tensor of atomic numbers with shape (nr_of_atoms_in_batch, 1, 1).
        # 'total_charge': Tensor of total charges with shape (n_system_in_batch).
        # 'positions': Tensor of atom positions with shape (nr_of_atoms_in_batch, 3).
        # 'pair_indices': Tensor of indices for atom pairs.


