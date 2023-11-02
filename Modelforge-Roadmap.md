# Roadmap

## Aims

The goal of this package is to provide reference implementations of published potentials, allowing for easy modification and adoption, and train them using a rational choice of hyper-parameter.
We store hyper-parameter together with model parameters to enable reproducible science.

The package contains several modules to define a neural network potential, the interaction with the training dataset, the training itself, and the shipping of the trained neural network potential. 
Training routines are flexible yet reproducible, and hyper-parameters are stored as model parameters and the training outcome.

## Package outline

### Overview
We will base our work on the following packages for specific tasks.

| Task          | Package       |
| ------------- | ------------- |
| Model definition  | `pytorch`  |
| QM calculations and dataset  | `QCarchive`, `QCSubmit`  |
| Experiment control, reproducibility, model shipping | `Data Version Control` | 
| units | `openff-units` |
| hyper-parameter selection and optimization | `ray` |



```python
modelforge
	datasets/ # retrieve and process datasets to enable efficient training  
	curation/ # 
	interface/ # interface to other molecular simulation packages
	potential/ # defines all operations needed to implement a nnp
	train/ # define hyper-parameters and their optimization and training routine 
	translate/ # translat models from pytorch into different frameworks
	utils/ # helper functions
```

### Dataset module

The dataset module provides functions and classes to retrieve, transform, and store QM datasets from QCArchive and delivers them as `torch.DataSet` or `LighningDataSet` to train NNPs. 
The dataset module implements the data curation, actions associated with data storage, caching, and retrieval, as well as the pipeline from the stored hdf5 files to the pytorch `dataset` class that can be used for training. 
The general workflow to interact with public datasets will be as follows:

1. obtaining the dataset
2. processing the dataset and storing it in a hdf5 file with standard naming and units
3. uploading to Zenodo and updating the retrieval link in the `dataset` implementation 

The specific dataset classes like `QM9Dataset` or `SPICEDataset` download a hdf5 file with defined key names and values in a particular format from Zenodo and load the data in memory. The values in the dataset need to be specified in the [[openMM unit system](http://docs.openmm.org/6.2.0/userguide/theory.html#units)](http://docs.openmm.org/6.2.0/userguide/theory.html#units). 
For each uploaded Zenodo dataset (in hdf5 format) we will generate a README.md that contains all labels and their respective units.
The public API for creating a `TorchDataset` is implemented in the specific data classes (e.g., `QM9Dataset`) and the `DatasetFactory`. 
The `TorchDataset` can be loaded in a `Pytorch` Dataloader. 

```python
modelforge
  datasets/ # defines the interaction with public datasets 
    dataset.py
      TorchDataset(torch.utils.data.Dataset) # A custom dataset class to wrap numpy datasets for PyTorch.
	* __init__(self, dataset: np.ndarray, property_name: PropertyNames)
	* __len__()
	* __getitem__(self, idx:int) -> Dict[str, torch.Tensor]
      HDF5Dataset() # Base class for data stored in HDF5 format.
        * _{to|from}_file_cache() # write/read high-performance numpy cache file (can change a lot)
        * _{from}_hdf5() # read our HDF5 format (reproducibility and archival) (also supports gzipped files)
	* _perform_transformations(label_transform: Optional[Dict[str, Callable]], transforms: Dict[str, Callable]) # transform any entry of the dataset using a custom function
      DatasetFactory # Factory class for creating Dataset instances.
	* create_dataset(data: HDF5Dataset, label_transform: Optional[Dict[str, Callable]],transform: Optional[Dict[str, Callable]]) -> TorchDataset
	# Creates a TorchDataset instance given an HDF5Dataset.
      TorchDataModule(pl.LighningDataModule) # A custom data module class to handle data loading and preparation for PyTorch Lightning training.
	* def __init__(self, data: HDF5Dataset, SplittingStrategy: SplittingStrategy,batch_size)
	* prepare_data()
	* setup()
	* {train|val|test}_dataloader()-> DataLoader					
    {qm9|spice}.py
      QM9Dataset(HDF5Dataset) # Data class for handling QM9 data.
      * properties_of_interest() -> List[str] # [getter|setter], entries in dataset that are retrieved  
      * available_properties() -> List[str] # list of available properties in the dataset
      * _download() # Download the hdf5 file containing the data from source.
    transformation.py # transformation functions applied to entries in dataset
    * default_transformations 
    utils.py
    RandomSplittingStrategy(SplittingStrategy)
    * split(dataset:TorchDataset) -> Tuple[Subset, Subset, Subset] # Splits the provided dataset into training, validation, and testing subsets
```

### Potential module

Provide re-implementations of neural network potentials. This includes processing a dataset to the specific input representation and the actual neural network implementation.   

The initial selection of NNPs will be a few key models that focus on inference speed, training speed, the ability to systematically improve them via (re)training, and simplicity of implementation. As a bonus, models that minimize message-passing rounds will be much more amenable to the [[local resampling trick](https://arxiv.org/abs/2305.05475)](https://arxiv.org/abs/2305.05475). 
Consider the generalization to use continuous element embedding instead of one-hot encoding.

- SchNET
- PaiNN
- TensorNEt
- SAKE
- AimNET2

```python
modelforge
  potential/
    models.py
      PairList(nn.Module)
      * forward(positions, atomic_subsystem_indices)
      LightningModuleMixin(pl.LightningModule) # mixing to use Lighning for any Module that inherits from BaseNNP
      * training_step
      * configure_optimizer
      BaseNNP(nn.Module) # any NNP inherits from BaseNNP
      * __init__(embedding, cutoff)
      * forward(inputs: Dict[str, torch.Tensor]) -> torch.Tensor
        Parameters
        ----------
        inputs : Dict[str, torch.Tensor]
            Inputs containing atomic numbers ('atomic_numbers'), coordinates ('positions') and pair indices ('pair_indices').
            - 'atomic_numbers': int; shape (nr_of_atoms_in_batch, 1), 0 indicates non-interacting atoms that will be masked
            - 'total_charge' : int; shape (n_system_in_batch)
            - 'positions': float; shape (nr_of_atoms_in_batch, 3)

```
