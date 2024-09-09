# Architecture building blocks

## Representation
It is essential to choose a representation to characterize atomic-scale systems, identify similarities and symmetries, and form the basis for effective statistical learning schemes of energies and other properties.
To enable efficient interpolation between structures, the representation used as the input for the potential should encode the system's physical features as well as the problem's symmetries, such as invariance with respect to O(3), namely rotation, translation, and permutation of identical atoms.

### Behler-Parrinello Symmetry Functions

All the symmetry functions describe the correlations between atoms in a neighborhood $N$ of a central atom with index $i$. The pairwise ($G_2$) symmetry function describes pair correlations between atoms as follows

$$
G_2^i = \sum_j e^{-\mu( R_{ij} - R_{s})^2}
$$
with $\mu$ and $R_{s}$ as parameters controlling the width and the position of the Guassien with respect to the central atom.

### Radial basis functions

### Angular basis functions

## Interactions

## Postprocessing