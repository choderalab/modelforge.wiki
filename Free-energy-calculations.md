## Free energy calculations

This section discusses the preparation for relative and absolute free energy calculations using neural network potentials (NNPs). 
We outline the treatment of dummy atoms, the implications of energy mixing and parameter mixing approaches, and strategies that avoid generating unphysical states, ensuring a smooth and efficient transformation between the two topologies of interest.

The free energy between two states is given by

$$
\Delta A_{i\mapsto j} = -k_BT \ln \frac{Q_j}{Q_i}
$$

with:
- $\Delta A_{i\mapsto j}$ as the Helmholtz free energy difference,
- $k_B$ as the Boltzmann constant
- $T$ as the temperature
- $Q_{i}$ and $Q_{j} are the configurational partition functions of states $i$ and $j$

The partition function $Q_i$ is given by

$$
Q_i = \int e^{-\beta U(\vec{x})} d\vec{x}
$$

with:
- $\beta = \frac{1}{k_BT}$
- $U_i(\vec{x}) as the potential energy of the system in state $i$ as a function of the coordinates $\vec{x}$


## Dummy Atoms in Free Energy Calculations

In alchemical free energy calculations, especially when transforming between molecules of different sizes or topologies, dummy atoms are introduced to maintain a constant number of particles.
Dummy atoms are placeholders that do not interact with the environment or other atoms when fully decoupled. 
They facilitate transformations where a direct one-to-one mapping of atoms between initial and final states is impossible.

**Challenges with dummy atoms in NNPs**:
- **Lack of intramolecular interactions**: When dummy atoms are fully decoupled (no bonded or nonbonded interactions), they lack the forces necessary to maintain meaningful positions relative to the rest of the system.
- **Sampling inefficiency**: without proper constraints, dummy atoms can drift freely, leading to poor phase space overlap between adjacent alchemical states ($\lambda$-states). This results in increased statistical errors and inefficient sampling.
- **Unphysical configurations**: The training domain of the NNP restricts the use of dummy atoms to physical reasonable configurations that are evaluated. In other words, there can't be a carbon atom with five hydrogens.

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


### Absolut free energy calculations
 
Interactions can be decoupled by scaling $A_{i,j}(\lambda)$ as:

$$
A_{i,j}(\lambda) = \lambda A_{i,j}
$$
