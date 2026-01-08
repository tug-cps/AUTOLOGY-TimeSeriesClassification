#%%
import os
import calendar

import pandas as pd
from pytz import timezone
from sklearn.base import BaseEstimator, TransformerMixin
from datetime import datetime, timedelta

ALLOW_CHILD_CLASSES_DEFAULT = False # set the default for using child classes

class DataManager:
    """
    Manages the loading, saving, and statistics calculation of single dataset objects.
    Loads datasets from specified folders, handles metadata, and exports selected data.
    
    Input EITHER dict of folder_paths with id of data
    OR path to entire data_folder containing all datasets in it (id will be set to first word in folder name)
    
    Args:
        folder_path_dict (dict): A dictionary mapping dataset IDs to their respective folder paths and metadata.
        data_folder (str, optional): A path to a parent folder containing all datasets; IDs are inferred from folder names.
        load_data (bool, optional): If True, loads data from every dataset upon initialisation.
        tz_info (dict, optional): A dictionary containing time zone information for each dataset ID. Correct timezone is cirictal dataset because Time_Splitter need correct timezone to split data correctly
        allow_child_classes (bool, optional): Determines whether child classes are allowed when loading datasets.
    """
    
    CLASS_HIERARCHY = {
        'time': [],
        'temp': ['temp_in', 'temp_out', 'temp_water', 'temp_util'],
        'pressure': [],
        'wind_direction': [],
        'wind_speed': [],
        'light': ['light_irradiance', 'light_luminosity', 'light_lux'],
        'aq': ['aq_hum', 'aq_co2', 'aq_voc', 'aq_particle'],
        'counter': ['counter_electricity', 'counter_heating', 'counter_cooling'],
        'pc': ['pc_light', 'pc_hvac', 'pc_pv'],
        'switch': ['switch_ac', 'switch_light'],
        'open_windoor': [],
        'noise': [],
        'occupancy_count': [],
        'flow_water': [],
        'flow_air': [],
        'fan_speed': [],
        'percent': ['percent_valve', 'percent_fan'],
        'none': [],
        'bin': []
    }

    # init object with list of folder paths directly to folders containing all files of one dataset and its classification.csv
    def __init__(self, folder_path_dict={}, data_folder=None, load_data=True, tz_info=None, allow_child_classes=ALLOW_CHILD_CLASSES_DEFAULT):
        # Example dataset_id: Full name is folder name, id is first word of folder name
        # "Belgium" : {"name": "Belgium HVAC data simulation", "path": "../data/label_output_folder/test", "id": "Belgium"}
        
        # Create Dataset Object from the files in given folder
        self.datasets = {} # dict of dataset_id : Dataset object
        self.allow_child_classes = allow_child_classes
        
        if (data_folder is not None):
            os.walk(data_folder)
            for root, dirs, _ in os.walk(data_folder):
                for folder in dirs:
                    current_id_gen = folder.split(" ")[0]
                    # create automatic folder_path_dict from data_folder
                    folder_path_dict[current_id_gen] = {"name" :folder,
                                                        "path" : os.path.join(root, folder)} 

        if (len(folder_path_dict) > 0): # execute if not empty
            stats_list = []
            for dataset_id, dataset_dict in folder_path_dict.items():
                self.datasets[dataset_id] = Dataset(dataset_dict['name'], dataset_dict['path'], dataset_id, dataset_timezone=tz_info[dataset_id] if tz_info else 'UTC')

                print(f"Loading dataset {self.datasets[dataset_id].unique_id} from {self.datasets[dataset_id].data_folder}")
                
                if load_data:
                    # let dataset load data that are needed for statistics
                    self.datasets[dataset_id].load_data(allow_child_classes=self.allow_child_classes)
                    stats = self.datasets[dataset_id].get_statistics()
                    stats_list.append(stats)
                    print(stats)
                    
        else: 
            raise ValueError("No folder paths or data folder given (or data_folder is empty)")

    def get_datasets(self, id_list=None):
        '''returns list of selected dataset objects, if id_list is None it will return all datasets'''
        if id_list is None:
            id_list = self.datasets.keys()
            
        valid_ids = [id for id in id_list if id in self.datasets]
        invalid_ids = [id for id in id_list if id not in self.datasets]

        for id in invalid_ids:
            print(f"{id} was not found in the database")

        return {id: self.datasets[id] for id in valid_ids} if valid_ids else None

    def add_dataset(self, dataset):
        self.datasets[dataset.unique_id] = dataset

    def remove_dataset(self, dataset_id):
        if dataset_id in self.datasets:
            del self.datasets[dataset_id]
            
    def get_total_dataset_stats(self):
        total_distribution = {
        'class_distribution': pd.Series(dtype='int64'),
        'unit_distribution': pd.Series(dtype='int64')
        }

        for name_, dataset in self.get_datasets().items():
            dist_dict = dataset.get_statistics()
            class_distribution = dist_dict['class_distribution']
            unit_distribution = dist_dict['unit_distribution']
            total_distribution['class_distribution'] = total_distribution['class_distribution'].add(class_distribution, fill_value=0)
            total_distribution['unit_distribution'] = total_distribution['unit_distribution'].add(unit_distribution, fill_value=0)
            
        return total_distribution
    
class Dataset:
    """
    Represents a single dataset with its name, folder path, unique ID, and data.
    Handles loading and saving of dataset data, and calculation of dataset-specific statistics.
    One dataset can contain multiple data files, but only one classification file.
    Correct timezone information is critical to function of following Preprocessing steps!

    Args:
        name (str): The name of the dataset for easier handling.
        data_folder (str): The folder path where the dataset's files are stored.
        unique_id (str): A unique identifier for the dataset.
        classification_file_name (str, optional): The name of the classification file within the dataset folder. Defaults to "classifications.csv".
        dataset_timezone (str, optional): The timezone of the dataset. Defaults to "UTC".


    """
    def __init__(self, name, data_folder, unique_id, classification_file_name = "classifications.csv", dataset_timezone = "UTC"):
        self.name = name
        self.data_folder = data_folder
        self.unique_id = unique_id
        self.classification_file_name = classification_file_name
        self.timezone = dataset_timezone

        self.data_file_names = None # list of all full paths
        self.classification_metadata = None
        

        # data and data_list are filled when load_data() is called
        self.data_list = [] # list of dicts [{col_name, col_id, length, col_data}, {}, ...]
        self.data = pd.DataFrame() # df of same shape as data_list
        
        self.col_id = 1  # Initial column ID - ids are unique for this entire dataset -> other datasets can have same ids but will have prefix
        self.column_mapping = {} # mapping of col_id to (file, col_name)
        self.refresh_data_file_names()

    def refresh_data_file_names(self): # updates self.data_file_names
        self.data_file_names = \
        [os.path.join(self.data_folder, file) for file in os.listdir(self.data_folder) \
        if (file.endswith('.csv') or file.endswith('.json') or file.endswith('.xlsx') or file.endswith('.xls')) and file != self.classification_file_name]

        # cross check if validation files are present, does NOT check if all columns are properly labeled
        self.data_file_names = [os.path.basename(file) for file in self.data_file_names]

        with open(os.path.join(self.data_folder, self.classification_file_name), 'r') as f:
            classification_df = pd.read_csv(f)
            classification_df['filename'] = classification_df['filename'].apply(os.path.basename)
            self.classification_metadata = classification_df

        # remove duplicates
        unique_filenames_classification_file = set(classification_df['filename'])
        mismatches = [file for file in self.data_file_names if file not in unique_filenames_classification_file]

        if mismatches:
            raise ValueError(f"The following files are missing in the classification dataframe: {mismatches}")
    
        return self.data_file_names

    def get_classifications(self, file):
        '''Get the classifications for the specified file'''
        if self.classification_metadata is None:
            raise ValueError("Classification metadata not loaded")
        
        current_classifications = self.classification_metadata[self.classification_metadata['filename'] == file]
        classifications_dict = {}
        
        for index, row in current_classifications.iterrows():
            header = row['header']
            class_label = row['class']
            unit = row['unit']
            new_header = f"{header}_{class_label}"
            classifications_dict[new_header] = {"class": class_label, "unit": unit, "original_header": header}
        
        return classifications_dict

    def load_data(self, normalise_tz=True, single_columns_only=True, allow_child_classes=True):
        '''This method will load all specified data files from self.data_folder
        
        Args:
        normlaise_tz (bool): if True,  
        allow_child_classes (bool): if False, all hierachial sub-classes will be grouped as their parent classes
        single_columns_only (bool): if True will return a dict of single column pd.Dataframes(), set False only for testing! 
        '''

        self.refresh_data_file_names()
        
        # Get unique data file paths
        unique_filenames = self.data_file_names

        output_data = []

        for file in unique_filenames:
            current_classifications = self.get_classifications(file) # get classifications for current file

            with open(os.path.join(self.data_folder, file), 'r') as f:
                if file.endswith('.csv'):
                    file_data = pd.read_csv(f, index_col=0)
                # elif file.endswith('.json'):
                #     file_data = pd.read_json(f)
                # elif file.endswith('.xlsx') or file.endswith('.xls'):
                #     file_data = pd.read_excel(f)
                else:
                    raise ValueError(f"Unsupported file: {file}")
                
                file_data.index = file_data.index.map(Dataset.convert_to_unix_timestamp)
                file_data.index = pd.to_datetime(file_data.index, unit='s')
                if file_data.index.duplicated().any():
                    file_data = file_data.groupby(file_data.index).mean()

                if normalise_tz & (self.timezone is not None):
                    file_data.index = file_data.index.tz_localize('GMT').tz_convert(timezone(self.timezone))

                if single_columns_only:
                    self.append_file_as_single_columns(output_data, file_data, current_classifications, allow_child_classes, file)
                                
                else: # only for testing, won't work with rest of code
                    col_ids = [f"{self.unique_id}_{i}" for i in range(self.col_id, self.col_id + len(file_data.columns))]
                    self.data[file] = {"col_names": file_data.columns.tolist(), "col_ids": col_ids, "shape": file_data.shape, "data": file_data}
                    for i, col in enumerate(file_data.columns):
                        self.column_mapping[col_ids[i]] = (file, col)
                    self.col_id += len(file_data.columns)
        
        self.data = pd.DataFrame(output_data) # this is only used for stats
        self.data_list = output_data
        return self.data_list
    
    def append_file_as_single_columns(self, output_data, file_data, current_classifications, allow_child_classes, file_name):
        """
        Appends all columns of file_data to the output_data list in-place.
        
        This method iterates over each column in the file_data, matches them with the metadata from current_classifications, 
        and appends structured column information, including metadata and the column's data, to output_data.
        
        Args:
            output_data (list): The list where processed column data from file_data will be appended.
            file_data (pd.DataFrame): The dataframe containing columns to be appended.
            current_classifications (dict): Metadata from classifications.csv for each column in this file
            allow_child_classes (bool): Flag indicating whether to allow child classes when assigning classifications.
            file_name (str): The name of the file being processed, used for mapping columns.
        """
        for idx, col in enumerate(file_data.columns):
            for new_header, meta in current_classifications.items(): # Fetch classification metadata and original headers for the current column
                
                if new_header == file_data.index.name:
                    continue
                
                if col in new_header:
                    col_id_str = f"{self.unique_id}_{self.col_id}"
                    col_cls = meta["class"]
                    if not allow_child_classes:
                        col_cls = self.get_parent_class(col_cls)
                    col_unt = meta["unit"]
                    
                    data = {
                        "col_id": col_id_str, # give unique column_id counting upwards for each file
                        "col_name" : meta["original_header"], 
                        "col_length": len(file_data[col]),
                        "col_time_diff": (file_data.index[-1] - file_data.index[0]).total_seconds() / 3600, # time diff in hours for statistics
                        "col_unit" : col_unt,
                        "col_class" : col_cls,
                        "col_data": file_data[col]
                        }
                    
                    output_data.append(data)
                    self.column_mapping[output_data[-1]["col_id"]] = {"file_name" : file_name, "col_name" : col}
                    self.col_id += 1
                    
        return None

    def get_statistics(self):
        '''Return the distribution of classes and units compared to the column time diffs for the entire dataset.'''
        if len(self.data) < 1:
            raise ValueError("Data not loaded")

        #self.data is a pd.df of {col_name, col_id, length, col_data}, {}, ...
        
        class_groups = self.data.groupby('col_class')['col_time_diff']
        unit_groups = self.data.groupby('col_unit')['col_time_diff']
        
        self.class_distribution = class_groups.sum()
        self.unit_distribution = unit_groups.sum()
        
        return {'class_distribution': self.class_distribution,
                'unit_distribution': self.unit_distribution,
                ## Add more statistics here..
                }

    def get_parent_class(self, class_name):
        for parent, children in DataManager.CLASS_HIERARCHY.items():
            if class_name == parent or class_name in children:
                return parent
        return class_name  # Returns the class name itself if no parent class is found

    def trace_column_id(self, col_id):
        """Backtrace file and column from col id
        returns:
        tuple (<file_name>, <col_name>)"""
        if self.column_mapping is None:
            raise ValueError("Data not loaded")
        return self.column_mapping.get(col_id, "Column ID not found")
    
    @staticmethod
    def convert_to_unix_timestamp(entry):
        '''Method to convert date information on datasets to unix timestamp is used by process_csv_files'''
        date_formats = [
            '%Y-%m-%d %H:%M %z',
            '%Y-%m-%d %H:%M:%S',
            '%Y/%m/%d %H:%M',
            '%Y-%m-%d',
            '%H:%M:%S'
        ]

        # Check if the entry is already a Unix timestamp
        # Also assumes integer entries (with no format) are in seconds
        try:
            if float(entry).is_integer():
                dt = datetime.fromtimestamp(int(entry))
                if 1970 <= dt.year <= datetime.now().year:
                    return int(entry)
        except ValueError:
            pass

        for date_format in date_formats:
            try:
                dt = datetime.strptime(entry, date_format)
                if date_format == '%Y-%m-%d %H:%M %z':
                    return int(dt.timestamp())
                elif date_format == '%H:%M:%S':
                    dt = datetime(1970, 1, 1, dt.hour, dt.minute, dt.second)
                    return calendar.timegm(dt.timetuple())
                else:
                    return calendar.timegm(dt.timetuple())
            except (ValueError, TypeError):
                continue
        
        # If none of the formats match, try to parse as a number of days
        # means if number is float it will be registered as days (for Belgium HVAC data (TP nonGT-RBC))
        try:
            if float(entry).is_integer() is False:
                days = float(entry)
                dt = datetime(1970, 1, 1) + timedelta(days=days)
                return calendar.timegm(dt.timetuple())
        except ValueError:
            raise ValueError("Unrecognized time entry format")



#%%

class DatasetLoader(BaseEstimator, TransformerMixin):
    """
    A scikit-learn compatible transformer that loads specified datasets from a DataManager object.
    Returns a combined DataFrame of the loaded datasets.

    Args:
        dataset_ids (list): A list of dataset IDs to be loaded from the DataManager.
        data_manager (DataManager): The DataManager object that manages the datasets.
        normalise_tz (bool, optional): If True, normalises the timezones of the datasets. Defaults to True.
        tz_overwrite (str, optional): Overwrites the timezone for all datasets if specified. Defaults to None.
    """

    def __init__(self, dataset_ids : list, data_manager : DataManager, normalise_tz=True, tz_overwrite=None):
        self.dataset_ids = dataset_ids
        self.data_manager = data_manager
        self.normalise_tz = normalise_tz
        self.tz_overwrite = tz_overwrite
        

    def fit(self, X=None, y=None):
        return self

    def transform(self, X=None):
        output_list = []
        for dataset_id, dataset in self.data_manager.datasets.items():  # dict of dataset_id : Dataset object
            if dataset_id not in self.dataset_ids:
                continue
            
            print(f"Loading {dataset_id}... ", end="")

            data_timezone = dataset.timezone
            if self.tz_overwrite is not None:
                data_timezone = self.tz_overwrite
            if not self.normalise_tz:
                data_timezone = None

            if len(dataset.data_list) < 1 :
                dataset.load_data(allow_child_classes=self.data_manager.allow_child_classes)

            for current_dataset_col in dataset.data_list:  
                current_dataset_col["dataset_id"] = dataset_id
                output_list.append(current_dataset_col)
            print("Done.")
            
        return output_list

#%%