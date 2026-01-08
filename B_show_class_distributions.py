# %%
from utils.data.data_manager import DataManager
from utils.visualization.plots import plot_class_distribution, plot_unit_distribution

### This file is used to plot class/unit distributions after labelling.

# Paths to the folder containing labelled datasets
data_folder = "data/label_output_folder"

data_manager = DataManager(data_folder = data_folder)
print("Loaded datasets:")
for dataset_id, dataset in data_manager.datasets.items():
    print(f"ID:\t{dataset_id}, Name: {dataset.name}, Path: {dataset.data_folder}")


# %% 
### Shows class distribution - separate for each dataset

for name, dataset in data_manager.get_datasets().items():
    plot_class_distribution({name:dataset.get_statistics()}, name)
    # This plots the amount of hours per class, NOT considering gaps in the data


# %%
### Plots both class and unit distributions for all datasets
total_distribution = data_manager.get_total_dataset_stats()

plot_class_distribution({'class': total_distribution}, 'Sensor Types')
plot_unit_distribution({'units': total_distribution}, 'Units')
# %%
