## Free energy calculations

We want to prepare for relative/absolute free energy calculations for pure ML systems. 
All of these approaches have an issue when multiple dummy atoms are required since additional bonded terms are needed to allow for phase space overlap. 

## Dummy atoms

There are multiple flavors of free energy calculations, and most of them (the alchemical transfer method is a notable exception) require dummy atoms (atoms that don't interact with their environment) if the free energy between two topologies is calculated that can not be fully mapped on each other (which is the usual case) in the canonical and microcanonical ensemble.

To calculate the free energy difference between two topologies that differ in the number of atoms, we typically gradually turn one topology into the other by scaling the interaction of some particles (the dummy atoms) with their environment as a function of a scaling parameter ($\lambda$) and sample the thermodynamic state at constant $\lambda$. 

### Energy mixing
Dummy atoms have been treated using energy mixing in the past, i.e., defining two topologies ($L1$ and $L2$) with a constant number of atoms, each having dummy atoms at $\lambda=0$ and $\lambda=1$, we can formulate the total energy as a linear combination of the two thermodynamic states $E_{L1}$ and $E_{L2}$ such that $E_{total} = \lambda * E_{L1} + (1-\lambda) * E_{L2}$. This requires two separate passes through the network using the topology for $L1$ and $L2$. This is simple but expensive.

### Parameter mixing for pairwise networks
Another approach is to have a topology containing the superset of the topologies (what has been called a single topology in the literature before) for relative free energies. Instead of performing a single pass with two endstate topologies (meaning particles are either fully interactive or non-interaction), we can directly scale pair interactions between atoms, gradually turning atoms off as a function of the scaling parameter. This does not have additional costs since only a single pass through the network is needed and requires minor modifications. The modification linearly scales the per-pair feature vectors for all pairs that contain a dummy atom. In most message-passing networks, a reduction operation calculates $E_i = \sum_{j}^N A_{i,j}$, with $A_{i,j}$ as interactions of atom $i$ with atom $j$. Often this operation does not appear as such directly, and there might be intermediate linear layers or residuals, but as long as it is possible to scale the contributions of the pair and set it to zero.     

