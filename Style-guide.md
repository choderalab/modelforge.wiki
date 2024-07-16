### General remarks

We try to use explicit and informative variable names that reflect intended use and/or what the variable contains. If the variable is a tensor we try to document the shape of the tensor in code and in function/method signatures. Some general rules about shape:
- if a tensor describes a per-atom or per-molecule property, the shape is (nr_of_atoms, nr_of_features). E.g., per_atom_energy has shape (nr_of_atoms, 1).
- if a tensor is used to index we are using flat tensors. E.g., the pairlist has shape (2, nr_of_pairs).

We are using the following standards:
- [per_atom|per_molecule]_[property] internally