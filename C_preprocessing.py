# %%
%load_ext autoreload
%autoreload 2

from sklearn.pipeline import Pipeline
from utils.data.preprocessing import FeatureExtraction, Preprocessing, Debugger, \
                          Time_Splitter, DataExport, PCATransformer
from utils.data.data_manager import DataManager, DatasetLoader, Dataset
from utils.visualization.plots import vis_plot_class_distribution
import os


# %%
# every Dataset in the data/label_output_folder/ will be loaded if load_all_data is set to True
#   if it is set to False then only the data in the data/label_output_data/test folder will be loaded
#   if you want to create a small test dataset drag every wanted file into the data/label_output_data/test folder
#       also include all classifications.csv files from each used dataset

data_folder = "data/label_output_folder"
load_all_data = True # set to False when testing


timezone_map = {
    'test': 'Asia/Bangkok',
    'Belgium': 'Europe/Brussels',
    "California": "America/Los_Angeles",
    "Thailand": "Asia/Bangkok",
    "ROBOD": "Asia/Singapore",
    "Smart": "Europe/London",
}

data_manager = DataManager(data_folder = data_folder, load_data = load_all_data, tz_info = timezone_map, allow_child_classes = False)

# Print loaded datasets
if load_all_data:
    print("Loaded datasets:")
    for dataset_id, dataset in data_manager.datasets.items():
        print(f"ID:\t{dataset_id}, Name: {dataset.name}, Path: {dataset.data_folder}")
    dataset_list = data_manager.get_datasets()
else:
    test_set = Dataset("test", "data/label_output_folder/test", "test", dataset_timezone = timezone_map["test"])
    print("Datasets not loaded, manual selection:",)
    data_manager.add_dataset(test_set)
    dataset_list = data_manager.get_datasets(["test"])
    
print("Selected following datasets: " + (", ").join(dataset_list))


# %%
## Note
# The Debuggers are defined so that the variables are saved in memory and can easily be accessed later for plotting.
#   (with debugger.X)
#   They can also be used to save the data as a pickle file and load it again. (mode = 'save' or 'load', path)
# To save the final preprocessed data, DataExport is used, which saves the data as a csv file.

debugger_1 = Debugger()
debugger_2 = Debugger()
debugger_featureex = Debugger()
debugger_pca = Debugger()
debugger_pre = Debugger()

file_name = "full_tsweekly_default"
pickle_file_name = "full_daily"
save_to_dir = "data/debugger_pickle"
os.makedirs(save_to_dir, exist_ok = True)
save_data = Debugger(mode = 'save', path = os.path.join(save_to_dir, pickle_file_name))
load_data = Debugger(mode = 'load', path = os.path.join(save_to_dir, pickle_file_name))


# Applies PCA transformation to the data and returns it. Can be used to plot the feature importance.
pca = PCATransformer(n_components = 5, svd_solver = 'full', exclude_columns = ['class', 'id', 'dataset-id', 'unit'])
################## Preprocessing pipeline ####################

preprocessing_pipeline = Pipeline(steps=[
    # The DatasetLoader loads and structures the data from the selected datasets.
    ('DatasetLoader', DatasetLoader(dataset_ids = dataset_list, data_manager = data_manager)),

    # Handles nans/missing values and splits the data into single column segments
    ('Preprocessing Step', Preprocessing(cleanup_method = "interpolate_time", fill_limit = 5, verbose = 1)),
    ('DebuggerPre', debugger_pre),

    # Splits the data into Time segments
    ('Time Splitting', Time_Splitter(grouping_mode = "W", time_offset = "0h", \
                         filter_threshold = 168, nan_method = 'ffill', start_on_monday = True)),

    # We usually save the data here and then load it again for testing feature extraction
    # ('save data', save_data),
    # ('load data', load_data),
    ('Debugger1', debugger_1),

    ('Feature Extraction', FeatureExtraction(mode = "default")),
    ('Feature Extract Data', debugger_featureex),

    # ('PCA', pca),
    # ('pca data', debugger_pca),
    ('Saving Data', DataExport(f"data/preprocessed_data/{file_name}.csv")),
], verbose=True)

# Applying the pipeline
processed_data = preprocessing_pipeline.fit_transform(None) # no X input since first Pipeline element does not use any X

# %%
vis_plot_class_distribution(debugger_1.X, plot_type = 'bar')

# %%
# 2 PCs needed; magnitude shows "feature importance" (based on pca);
pca.plot_feature_importance()
