# AUTOLOGY - Building IoT Timeseries Classification

## Predict class of unlabeled timeseries data from various IoT sources of different building data with minimal context

## Usage Sequence

Note:
We have used VS code ipykernel (VSCode Interactive Mode) for most of the Project.

### [Labelling Tool](A_labelling.py):  
- The labelling tool was created for consistent, reproducible and fast labelling of time-series columns in datasets. Explanation and Examples in: [Notebook](labelling_usage.ipynb)  

### [Plotting Class Distribution](B_show_class_distributions.py)  
- A brief example code on how to load data into DataManager class and how to visualise class/unit distributions of all time-series in all loaded datasets.

### [Preprocessing](C_preprocessing.py) 
- The preprocessing step consists of an sklearn.Pipeline at its core for flexible alterations of data transformation, feature extraction and debugging. DataManager class can be controlled with _load_all_data_ to either load all Datasets from a specified data folder or only select a subset of dataset or test set. Timezones are mapped to each dataset, ensuring correct alignment of time-based data. Once the data is loaded, a series of processing steps are applied and data is split in weekly or daily segments. Then Features are extracted with numerous options.
- The Debugger objects can be used to store and monitor the variables at different stages of preprocessing, allowing easy access to intermediate states of the data for further analysis, visualization or understanding.  
- A PCA transformer can be uncommented to plot the most significant features.  
For more information check source code and docstrings [utils/data/preprocessing.py](utils/data/preprocessing.py) 

### [Model Training & Evaluation](D_model-training.py)
- (optional) dropping of underrepresented classes
- sklearn.Pipeline with following steps:
  - (optional) dropping of features
  - TraintestSplit will avoid data leakage per time-series column (not per whole dataset)
  - (optional and unfinished) over/undersampling
  -  Model Training
-  Followed by plotting functions and a function to log all training data to mlflow (set run_name!)  
For more information check source code and docstrings [utils\training\models_and_training.py](utils\training\models_and_training.py) 


## ToDos

#### General
- [ ] Restructure code to avoid copies/deepcopies (switch from running the code in ipykernel to terminal-based execution)

#### Labeling

- [x] Implement Class Labeling
- [x] Implement Unit Labeling

  #### Datasets
  -  [x] [Belgium HVAC](https://zenodo.org/records/4721415)

  -  [x] [California Office Berkeley](https://zenodo.org/records/5951008)

  -  [x] [Smart Building Indoor Environmental Dataset](https://data.bris.ac.uk/data/dataset/fwlmb11wni392kodtyljkw4n2)

  -  [x] [Thailand Office Building](https://figshare.com/articles/dataset/CU-BEMS_Smart_Building_Electricity_Consumption_and_Indoor_Environmental_Sensor_Datasets/11726517)

  -  [x] [ROBOD Occupancy](https://figshare.com/articles/dataset/ROBOD_Room-level_Occupancy_and_Building_Operation_Dataset/19234530/7?file=36228765) (very little data; was not used)

  -  [ ] [Office office](https://zenodo.org/records/7371347)
  
  -  [ ] [Personal Comfort Preference Data in the Wild](https://doi.org/10.1145/3485730.3493693)
  
  -  [ ] [HVAC systems operating in faulted and fault-free state](https://www.nature.com/articles/s41597-023-02197-w)

  #### For More Datasets:
  - [labworks](https://bbd.labworks.org/dataset-search)
  - [openei](https://openei.org/wiki/Gateway:Buildings)
___

#### Preprocessing

- [x] Load data
  - [x] Load classes and units from separate classification support file
- [x] Split data into Chunks
  - Daily 24hr-cycles
  - Weekly 7 day cycles
- [x] Norm on common sampling rate (1hr)
- [x] Extract Features
  - [ ] Time periodicity values
  - [ ] Add holiday detection for weekly data features

___

#### Model Training

- [x] Implement basic models for benchmark with rule of thumb values
- [ ] Add advanced models ANN, RNN, LSTM, etc.
  - [ ] Research further possible model approaches..

___

#### Model Evaluating

- [ ] Test under-/oversampling against class imbalances.
- [ ] Model Optimisation?
- [ ] Visualise (Plots/Metrics):
  - [x] Classification Report
  - [x] Confusion Matrix
  - [ ] Feature Importance (XGBoost and RandomForest support it intrinsically)
  - [x] Mismatches per Dataset (Done but not very pretty)
- [ ] Create various plots to visualise performance

### Notes
