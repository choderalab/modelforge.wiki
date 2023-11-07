### Potential module

Provide re-implementations of neural network potentials. This includes processing a dataset to the specific input representation and the actual neural network implementation.   

The initial selection of NNPs will be a few key models that focus on inference speed, training speed, the ability to systematically improve them via (re)training, and simplicity of implementation. 
As a bonus, models that minimize message-passing rounds will be much more amenable to the [[local resampling trick](https://arxiv.org/abs/2305.05475)](https://arxiv.org/abs/2305.05475). 
Initially we will focus on the following NNPs:

- SchNET
- PaiNN
- TensorNEt
- SAKE
- AimNET2

The potential module is organized as following

```python
modelforge
  potential/
    models.py
      PairList(nn.Module)
      * forward(positions, atomic_subsystem_indices)
      LightningModuleMixin(pl.LightningModule) # mixing to use Lighning for any Module that inherits from BaseNNP
      * training_step
      * configure_optimizer
      BaseNNP(nn.Module) # any NNP inherits from BaseNNP
      * __init__(embedding, cutoff)
      * forward(inputs: Dict[str, torch.Tensor]) -> torch.Tensor
        Parameters
        ----------
        inputs : Dict[str, torch.Tensor]
            Inputs containing atomic numbers ('atomic_numbers'), coordinates ('positions') and pair indices ('pair_indices').
            - 'atomic_numbers': int; shape (nr_of_atoms_in_batch, 1), 0 indicates non-interacting atoms that will be masked
            - 'total_charge' : int; shape (n_system_in_batch)
            - 'positions': float; shape (nr_of_atoms_in_batch, 3)

```
