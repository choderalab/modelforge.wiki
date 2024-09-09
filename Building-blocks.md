# Representation
In molecular modeling and machine learning-based potentials, selecting an appropriate representation of atomic-scale systems is crucial. 
The representation must capture both the geometric and physical properties of the system, enabling efficient interpolation across configurations. Additionally, it must respect the inherent symmetries of the problem, such as the rotational, translational, and permutational invariances that arise from the fundamental group O(3).
These symmetries ensure that physically equivalent configurations produce identical predictions, a requirement for consistent statistical learning of energy and other molecular properties.


## Behler-Parrinello Symmetry Functions
The Behler-Parrinello symmetry functions provide a framework for encoding the local atomic environment, capturing both radial and angular correlations around a central atom. These functions are widely used in neural network potentials due to their ability to represent atomic interactions while respecting key symmetries.


### Radial symmetry functions
The radial symmetry function, often denoted as $G_2$, captures pairwise correlations between a central atom and its neighbors within a cutoff radius $r_c$. It is defined as:


$$
G_2^i = \sum_{j}  e^{-\mu( R_{ij} - R_{s})^2} f_c(R_{ij}),
$$

where $R_{ij}$ is the distance between atoms $i$ and $j$, and $\mu$ and $R_s$ are parameters that control the width and position of the Gaussian. The cutoff function $f_c(R_{ij})$ ensures that interactions smoothly decay to zero as the distance approaches $r_c$, thereby limiting the computational expense and enforcing locality in the interactions.


### Angular basis functions

Angular symmetry functions, such as $G_3$, capture three-body correlations by considering the relative angles between triplets of atoms in the local environment. The general form of the angular function is:

$$
G_{3}^{i} = \sum_j \sum_{k\ne j} (1+\lambda cos\theta_{ijk}) e^{-\mu(R_{ij}^{2}+R_{ik}^{2}+R_{jk}^{2})} f_{c}(R_{ij})f_{c}(R_{ik})
$$

where $\theta_{ijk}$ is the bond angle formed by atoms $i$, $j$, and $k$, and $\lambda$ and $\mu$ are tunable parameters that control the strength of angular correlations. This function encodes higher-order interactions, complementing the radial function in fully describing the local atomic environment.

These symmetry functions have been successfully employed in several neural network potentials, including SchNet, PaiNN, and AIMNet2, to accurately model atomic interactions while preserving rotational, translational, and permutational invariance.

## Fourier-Bessel Representations

To capture electronic structure more explicitly, Fourier-Bessel functions have emerged as a promising alternative. These functions form a basis set for representing the electron density in a system, making them well-suited for modeling properties derived from quantum mechanical calculations like density functional theory (DFT). The spherical Bessel functions are solutions to the Schrödinger equation under a zero potential $V(r)$, satisfying the Helmholtz equation:

$$
\nabla^2 + k^{2}\psi(d) = 0.
$$

with boundary conditions $\psi(r_c) = 0$. This ensures that the basis functions inherently respect the boundary conditions imposed by the finite spatial extent of the system. Fourier-Bessel representations can capture the spatial oscillations of the electron density, providing a natural framework for neural network potentials aiming to approximate electronic structure data such as the electron density $\langle \psi(r) | \psi(r) \rangle$.


### 



## Interactions

## Postprocessing