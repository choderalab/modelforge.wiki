## Free energy calculations

This section discusses the preparation for relative and absolute free energy calculations using neural network potentials (NNPs). 
We outline the treatment of dummy atoms, the implications of energy mixing and parameter mixing approaches, and strategies that avoid generating unphysical states, ensuring a smooth and efficient transformation between the two topologies of interest.


## Dummy Atoms in Free Energy Calculations

In many flavors of free energy calculations, especially when alchemical transformations between two molecules or topologies are performed, dummy atoms are introduced to represent atoms that do not interact with the environment. 
These dummy atoms allow the transition between two states that cannot be fully mapped onto each other, a common scenario in relative free energy calculations where the number of atoms in the two states differs. 
This interpolation is often controlled by a coupling parameter, $\lambda$, which controls the scaling of interactions between the system and its environment.

The challenge with dummy atoms arises because, in their fully decoupled state, they lack the intramolecular interactions necessary to maintain positions that allow for phase space overlap in free energy calculations.
With proper handling, this could lead to an efficient sampling of conformational space and affect the accuracy of free energy estimates.




