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

<!---
MW: I am actually not sure about this. They are for sure not pairwise potentials, but I am not sure if we can claim that they are not additative without testing this.
> [!IMPORTANT] 
> NNPs, particularly those based on message-passing architectures, are not pairwise additive. The total energy depends on the collective state of all atoms involved, and interactions are inherently many-body in nature. This characteristic allows NNPs to model complex molecular interactions more accurately than pairwise potentials but also introduces additional considerations when performing free energy calculations or interpreting the energy contributions within a system.
-->



## Dummy Atoms in Free Energy Calculations

In alchemical free energy calculations, especially when transforming between molecules of different sizes or topologies, dummy atoms are introduced to maintain a constant number of particles.
Dummy atoms are placeholders that do not interact with the environment or other atoms when fully decoupled. 
They facilitate transformations where a direct one-to-one mapping of atoms between initial and final states is impossible.

**Challenges with dummy atoms in NNPs**:
- **Lack of intramolecular interactions**: When dummy atoms are fully decoupled (no bonded or nonbonded interactions), they lack the forces necessary to maintain meaningful positions relative to the rest of the system.
- **Sampling inefficiency**: without proper constraints, dummy atoms can drift freely, leading to poor phase space overlap between adjacent alchemical states ($\lambda$-states). This results in increased statistical errors and inefficient sampling.
- **Unphysical configurations**: The training domain of the NNP restricts the use of dummy atoms to physical reasonable configurations that are evaluated. In other words, there can't be a carbon atom with five hydrogens.

## Dual topology/single coordinate

The dual topology/single coordinate method combines atoms from both the initial and final states into a single system with shared coordinates. Substructure matching is the base requirement to map two molecular graphs on each other.
This superset topology includes all atoms present in either state, and the interactions are modulated by a coupling parameter $\lambda$.

There are two obvious ways to compute the free energy difference for such a setup: **energy mixing** and **interaction scaling**.

### Energy mixing

It involves expressing the total potential energy $U_{\text{total}}$ as a weighted sum of the energies of the initial ($L_1$) and final ($L_2$) states:

$$
U_{\text{total}}(\vec{x}; \lambda) = \lambda U_{L_1}(\vec{x}) + (1- \lambda) U_{L_2}(\vec{x})
$$

**Considerations**:
- requires two separate evaluations (passes through the neural network), one for each topology, at each step.
- ensures physical realism of the configuration passed through the network
- trivial to implement

### Interaction scaling

Given that NNPs are not pairwise additive but instead rely on many-body interactions captured via message passing, we need to scale messages instead of interactions.

> [!IMPORTANT] 
> We could also implement this using 3 different pairlists, but in that case we have the same computing costs as with **energy scaling**.

#### Message passing framework


In message-passing neural networks (MPNNs), the energy is not computed as a sum over pairwise interactions but is derived from iterative updates that capture many-body interactions. Each atom's embedding $h_i$ is updated based on the messages received from its neighbors:

$$
h_i^{l+1} = \phi (h_i^l, \sum_{j\in N(i)} s_{i,j}(\lambda) * m_{j \mapsto i}^l)
$$

 

with:
- $h_i^l$ as the embedding of atom $i$ at layer $l$
- $\phi$ as a learnable function
- m_{i\mapsto i}^l is the message from atom $j$ to atom $i$
- s_{i,j}(\lambda) is the scaling factor for itneractions between atom $i$ and $j$

s_{i,j}(\lambda) modulates the influcne of neighboring atoms on the embedding of atom $i$ based on coupling parameter $\lambda$. Scaling is applied at the level of atom pairs, but the effect on $h_i$ is non-linear and depends on the collective set of messages and the network's depth.

Following this approach it is also possible to interpolate between different states $L_1$ and $L_2$:

$$
h_i^{l+1} = \phi (h_i^l, \sum_{j\in N(i)} [s_{i,j}(\lambda) * m_{j \mapsto i}^{l, L_1} + (1-s_{i,j}(\lambda)) * m_{j \mapsto i}^{l, L_2}]
$$

This approach combines messages from two different states, allowing for a transition between topologies.

## Absolute Free Energy calculations

See [Computing hydration free energies of small molecules with first principles accuracy](https://arxiv.org/abs/2405.18171) for an application of this principle.

<!---
Remember that $E_{\text{total}} - E_{\text{solute-solute}} + E_{\text{solvent-solvent}} = E_{\text{interaction}}$ does not hold for non-additative force fields. 
-->

To perform absolute free energy calculations, we can decouple a molecule from its environment by scaling the messages between solute and solvent atoms:

$$
s_{i,j}(\lambda) = 
\begin{cases}
\lambda,~ \text{if}~i \in \text{solute,} j \in \text{solvent or vice versa} \\
1, ~ \text{otherwise}
\end{cases}
$$