## Free energy calculations

This section discusses the preparation for relative and absolute free energy calculations using neural network potentials (NNPs). 
We outline the treatment of dummy atoms, the implications of energy mixing and parameter mixing approaches, and strategies that avoid generating unphysical states, ensuring a smooth and efficient transformation between the two topologies of interest.

The free energy between two states is given by

$$
\Delta A_{i,j} = -k_BT \ln \frac{Q_j}{Q_i}
$$

and $Q_i$ or $Q_j$ is given by

$$
\int e^{-\beta U(\vec{x})} d\vec{x}
$$

## Dummy Atoms in Free Energy Calculations

In many flavors of free energy calculations, mainly when alchemical transformations between two molecules or topologies are performed, dummy atoms are introduced, representing atoms that do not interact with the environment while keeping the number of atoms constant. 
These dummy atoms allow the transition between two states that cannot be fully mapped onto each other, a common scenario in relative free energy calculations where the number of atoms in the two states differs. 
This interpolation is often controlled by a coupling parameter, $\lambda$, which controls the scaling of interactions between the system and its environment.

The challenge with dummy atoms arises because, in their fully decoupled state, they lack the intramolecular interactions necessary to maintain positions that allow for phase space overlap in free energy calculations.
Without proper handling (i.e., positional restraints), this leads to an inefficient sampling of conformational space and affects the accuracy of free energy estimates.

## Dual topology/single coordinate

The topology is defined as the superset of two or more topologies where all atoms are present. Which atoms are interacting is defined by the thermodynamic state that is sampled.

### Energy mixing

One of the classical approaches for calculating free energy differences is **energy mixing**.
If $L_1$ and $L_2$ represent the system at $\lambda=0$ and $\lambda=1, the total energy of the system is described as linear combination of the energies of these two states:

$$
U_{\text{total}} = \lambda U_{L_1} + (1- \lambda) U_{L_2}
$$

In practice, this method requires two separate evaluations (passes through the neural network), one for each topology. 
Although simple, this approach can be computationally expensive due to the need to evaluate both topologies at each value of $\lambda$.
The advantage of energy mixing is that it prevents the generation of unphysical states, as two physical topologies always represent the system.

### Parameter Mixing for Pairwise Networks

In the pairwise interaction formulation, the energy of atom $i$ is represented as the sum of its interactions with all other atoms $j$, typically computed in message-passing neural networks as:

$$
E_i = W(\sum_j A_{i,j})
$$

with $W : \mathbb{R}^F \mapsto \mathbb{R}$ as learnable mapping and $A_{i,j} representing the interaction between atom $i$ and atom $j$.
Interactions can be decoupled by scaling $A_{i,j}(\lambda)$ as:

$$
A_{i,j}(\lambda) = \lambda A_{i,j}
$$

or scaled by:
$$
A_{i,j}(\lambda) = \lambda A_{i,j}^{L_1} + (1-\lambda) A_{i,j}^{L2}
$$


There are at least two scenarios in which this is useful:

$$$ Absolut free energy calculations
 
Interactions can be decoupled by scaling $A_{i,j}(\lambda)$ as:

$$
A_{i,j}(\lambda) = \lambda A_{i,j}
$$
