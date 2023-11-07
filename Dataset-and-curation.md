### Dataset module

The dataset module provides functions and classes to retrieve, transform, and store QM datasets from QCArchive and delivers them as `torch.DataSet` or `LighningDataSet` to train NNPs. 
The dataset module implements actions associated with data storage, caching, and retrieval, as well as the pipeline from the stored hdf5 files to the pytorch `dataset` class that can be used for training. 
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
        * _{from}_hdf5() # read our HDF5 format (reproducible and archival) (also supports gzipped files)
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
