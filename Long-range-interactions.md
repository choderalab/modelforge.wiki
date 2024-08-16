## Long range interactions in Neural Network Potentials

### Introduction

The most straightforward approach to including long-range interactions in neural network potentials is to use an analytical expression for the electrostatic and long-range dispersion contribution and predict their input parameters. For long-range electrostatics this means that we want to predict partial charges in addition to atomic energies, and use an implementation of the Coulomb potential (or its derivatives that are better suited for cutoffs). This assumes that the total energy of a system can be decomposed into a short-range total energy (which is predicted by the neural network potential within its cutoff), a long-range interaction, and long-range dispersions, which are not directly predicted by the network. 

Some neural network potentials can already output partial charges (e.g., PhysNet and AimNet2), while others can be easily modified. To make all networks output additional per-atom properties, we follow the following approach: 
- if possible, we implement an output head for each scalar value that should be predicted (a final linear layer unique to each prediction task). This makes the predictions independent and modular and allows for easy extension.   
- if that is not possible (either because the model does not have output heads (e.g. PhysNet), or because the general architecture does not support it) we can also change the dimension of the output of the last layer and return a vector instead of a scalar per atom.

PhysNet
^^^^^^^^^^

PhysNet is a message-passing network; in each round of message passing, it predicts the residuals to per-atom properties. To expand the number of per-atom properties predicted, the output layer (which defines the output of the residual vector) can be set to an arbitrary number. 

SchNet
^^^^^^^^^^

SchNet refines an embedding vector using distance based feature vectors. The refined feature vector is then passed through an output layer that predicts a single, per-atom property. For each additional per-atom property we have added a different output layer.

ANI2x
^^^^^^^^^^

ANI2x generates a feature vector and passes it through an atomic multi-layer perception (i.e., one MLP per element). The final layer of the MLP reduces the input to a single value. TO allow arbitrary number of per-atom scalar output we added different atomic output layers.



