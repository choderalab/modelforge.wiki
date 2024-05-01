## Basics

We use [Pytorch Lightning](https://lightning.ai/docs/pytorch/stable/) to train the implemented potentials.
To obtain a `plLightningModule` instead of a `torch.nn.Module` the keyword `training` has to be passed to the `NeuralNetworkPotentialFactory.create_nnp`. 
This will tell the factory to initialize the requested model and pass it to the `TrainginAdapter`, which then can be trained using Pytorch Lightning.   

```python
from modelforge.potential import NeuralNetworkPotentialFactory
# Set up model
model_trainer = NeuralNetworkPotentialFactory.create_nnp("training", "ANI2x")
```

To train the model we then need to set up the trainer and fit the model on a training set.
```python
# set up traininer
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

trainer = Trainer(
    max_epochs=10_000,
    num_nodes=1,
    devices=1,
    accelerator="cpu",
    logger=logger,  # Add the logger here
    callbacks=[
        EarlyStopping(monitor="val_loss", min_delta=0.05, patience=20, verbose=True)
    ],
)


# Run training loop and validate
trainer.fit(model, dataset.train_dataloader(), dataset.val_dataloader())
```

A complete training example is provided in the [training script](https://github.com/choderalab/modelforge/blob/main/scripts/training.py).

## Atomic self-energies

Energies obtained using quantum mechanics typically contain an atomic energy offset, often called atomic self-energies. 
These self-energies are the energies that remain if a system loses every interatomic interaction (e.g., by increasing the interatomic distances to infinity (or, more realistically, above the interaction cutoff)).
It has been observed that removing this offset helps with learning rates. 
Removing the offset does not change the width of the dataset energy distribution, i.e. (E_min - E_max) == (E_min_offset - E_max_offset), but moves the distribution closer to zero.
Besides faster training convergence this is also relevant for numerical reasons: typically, the training is performed in single precision and removing the offset increases the possible training precision.

We suggest always training on energies that have the atomic self-energies removed.
`Modelforge` provides methods to perform this during the setup of the dataset, and by default, self-energies are removed:
```python
dataset.prepare_data(remove_self_energies=True, normalize=False)
``` 

