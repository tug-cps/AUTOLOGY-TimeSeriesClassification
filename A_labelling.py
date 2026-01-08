import os
import pandas as pd
import pprint
import re
import itertools
import pickle
import json

class DataClassifier:
    """
    A class to classify data headers from timeseries data and suggest appropriate classes and units based on predefined keywords.
    """
    #Class variables
    Command_tuple = ("show", "add", "classes") # commands that require repeated input
    
    def __init__(self, input_folder, output_folder, classification_folder, keyword_units = None, keyword_classes = None, starting_report = False, skip_all = False):
        """
        Initialize the DataClassifier with necessary folders and keywords.

        Args:
            input_folder (str): Path to the folder containing timeseries Datasets.
            output_folder (str): Path to the folder where outputs will be saved.
            classification_folder (str): Path to the folder where classification csv file will be saved.
            keyword_units (dict, optional): A dictionary of units and associated keywords. Defaults to loading from a JSON file.
            keyword_classes (dict, optional): A dictionary of classes and associated keywords. Defaults to loading from a JSON file.
            starting_report (bool, optional): Flag to start with generating a classification report. Defaults to False.
            skip_all (bool, optional): Flag to skip manual classification for all headers. Defaults to False.
        """

        self.input_folder = input_folder
        self.output_folder = output_folder
        self.classification_folder = classification_folder
        self.starting_report = starting_report
        self.skip_all = skip_all

        if keyword_units is None:
            self.keyword_units = self.load_json("data/init_keywords/keyword_units.json")
        else:
            self.keyword_units = keyword_units

        if keyword_classes is None:
            self.keyword_classes = self.load_json("data/init_keywords/keyword_classes.json")
        else: 
            self.keyword_classes = keyword_classes

        self.unmatched_headers = []
        self.filename_pretty = ""
        
        os.makedirs(output_folder, exist_ok=True)

    def load_json(self, file_path):
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return json.load(f)
        else:
            return {}

    def suggest_class(self, header):
        header_lower = header.lower()

        def find_suggestion(keyword_dict):
            for key, keywords in keyword_dict.items():
                for keyword in keywords:
                    if isinstance(keyword, str):
                        if keyword.lower() in header_lower:
                            return key
                    else:
                        if all(keyword_part.lower() in header_lower for keyword_part in keyword):
                            return key
            return None 
        
        class_suggested = find_suggestion(self.keyword_classes)
        unit_suggested = find_suggestion(self.keyword_units)

        return class_suggested, unit_suggested


    def process_files(self, export_renamed_data = False):
        if self.starting_report:
            self.report()
            return
            
        classification_data = []

        def load_files(file_path):
            if file_path.endswith('.csv'):
                return pd.read_csv(file_path)
            elif file_path.endswith('.json'):
                return pd.read_json(file_path)
            return None
        
        
        for root, _, files in os.walk(os.path.normpath(self.input_folder)):
            print(root)
            for filename in files:
                if not (filename.endswith('.csv') or filename.endswith('.json')):
                    continue
                self.filename_pretty = filename.rsplit(".",1)[0]
                file_path = os.path.join(root, filename)
                df = load_files(file_path)
                
                print(f"Evaluating {file_path}")
                
                new_headers = []
                for header in df.columns:
                    class_suggested, unit_suggested = self.suggest_class(header)
                    unit_accepted = unit_suggested

                    if self.skip_all and (class_suggested is not None) and (unit_suggested is not None):
                        class_accepted = class_suggested
                        unit_accepted = unit_suggested
                    
                    else:
                        print(f"\nHeader: {header.lower()}")
                        print(f"Suggested class: {class_suggested if class_suggested else 'Unknown'} with unit: {unit_suggested if unit_suggested else 'Unknown'}" \
                                "   (Accept: 'y', skip one: 's', 'skipall', add_keywords: 'add' or 'addu' for units, show: 'show', show classes: 'classes')")

                        while True: # Loops when repeated input is necessary 
                            user_input = input("Enter class or command: ").strip()
                            if (user_input in self.keyword_classes) or (str(user_input) in ["exit", "cancel", "y", "skip", "s", "skipall", "sa"]):
                                break # skip loop if class or command should skip the loop
                            if user_input.startswith(DataClassifier.Command_tuple): # check if input is a valid command
                                if user_input.split(" ")[0] == "show":
                                    # prints first 5 rows of the data
                                    print(df[header].head())
                                    user_input = ""  # set user_input to None to repeat prompt

                                elif user_input == "classes":
                                    # prints all defined classes
                                    print(list(self.keyword_classes.keys()))
                                    user_input = ""

                                elif user_input.split(" ")[0] == "add":
                                    # func(keyword, classname)
                                    # Command:      "add <keyword> <class>" 
                                    #   or:         "add <class>""
                                    target_keyword = ""
                                    target_class = ""
                                    command = user_input.split(" ")
                                    if len(command) <= 2:
                                        if len(command) == 1:
                                            print("Use add <keyword> <class> to add specified keyword to class or add <class> to add current header name as keyword to suggested class.")
                                        elif len (command) == 2:
                                            target_keyword = header
                                            target_class = command[1]
                                    else:
                                        target_keyword = command[1]
                                        target_class = command[2]
                                        
                                    if str(target_class) in self.keyword_classes.keys():
                                        if target_keyword is None: 
                                            print("Cannot add suggested class: None")
                                        else: 
                                            self.add_keyword(target_keyword, target_class)
                                        
                                    user_input = ""

                                elif user_input.split(" ")[0] == "addu":
                                    # same as add but for units
                                    target_keyword = ""
                                    target_unit = ""
                                    command = user_input.split(" ")
                                    if len(command) <= 2:
                                        if len(command) == 1:
                                            print("Use addu <keyword> <class> to add specified keyword to class or addu <class> to add current header name as keyword to suggested class.")
                                        elif len (command) == 2:
                                            target_keyword = header
                                            target_unit = command[1]
                                    else:
                                        target_keyword = command[1]
                                        target_unit = command[2]
                                        
                                    if str(target_unit) in self.keyword_units.keys():
                                        if target_keyword is None: 
                                            print("Cannot add suggested unit: None")
                                        else: 
                                            self.add_keyword_unit(target_keyword, target_unit)

                                    user_input = ""


                                # Suggest new class
                                class_suggested, unit_suggested = self.suggest_class(header)
                                print(f"\nHeader: {header.lower()}")
                                print(f"Suggested class: {class_suggested if class_suggested else 'Unknown'} with unit: {unit_suggested if unit_suggested else 'Unknown'}" \
                                        "   (Accept: 'y', skip one: 's', 'skipall', add_keywords: 'add' or 'addu' for units, show: 'show', show classes: 'classes')")

                            else:
                                if user_input != "":
                                    print("Invalid class or command. Please enter a valid class, 's', or a command.")    
                                user_input = input("Enter class or command: ").strip()

                        if user_input in ['skip', 's']:
                            class_accepted = "nan"
                            self.unmatched_headers.append(header)
                        
                        # skip all classes and units
                        if user_input in ['skipall', 'sa']:
                            # skips to next header with no matching keywords
                            self.skip_all = True
                            class_accepted = class_suggested if class_suggested else None
                            unit_accepted = unit_suggested
                            if class_accepted is None:
                                self.unmatched_headers.append(header)


                        # accept suggested input
                        if user_input == 'y':
                            # accept suggested class and unit for the current header
                            class_accepted = class_suggested if class_suggested else None
                            unit_accepted = unit_suggested
                            if class_accepted is None:
                                self.unmatched_headers.append(header)

                        if user_input == 'exit':
                            # exit the program and saves the current labelled data
                            if len(classification_data) != 0:
                                print("Process terminated, but classification data was saved.")
                            else:
                                print("Process terminated.")
                            self.save_file(classification_data)
                            return
                        
                        if user_input == 'cancel':
                            # cancels the labelling process and does not save any data
                            print("Process cancelled.")
                            return
                        
                    classification_data.append({
                        'filename': os.path.join(root, filename),
                        'header': header,
                        'class': class_accepted if class_accepted else "none",
                        'unit': re.sub(r'[()\[\]<>]', '', unit_accepted) if unit_accepted else "none"
                    })

                    new_header = f"{header}_{class_accepted}" if class_accepted else header
                    new_headers.append(new_header)
                
                if export_renamed_data:
                    df.columns = new_headers
                    path_components = os.path.normpath(self.input_folder).split(os.sep)
                    if "label_input_folder" in path_components:
                        target_index = path_components.index("label_input_folder")
                    elif "data" in path_components:
                        target_index = path_components.index("data")
                    else:
                        target_index = 0
                    dataset_name = path_components[target_index + 1]

                    output_path_folder = os.path.join(self.output_folder, dataset_name)
                    os.makedirs(output_path_folder, exist_ok=True)
                    output_path = os.path.join(output_path_folder, filename)
                    if filename.endswith('.csv'):
                        df.to_csv(output_path, index=False)
                    else:
                        df.to_json(output_path)
        
        self.save_file(classification_data)
            
        print("All files processed and classification data saved.")
        if self.unmatched_headers:
            print("Unmatched headers:", self.unmatched_headers)

    def add_keyword(self, keyword, class_name):
        if class_name in self.keyword_classes:
            if keyword not in self.keyword_classes[class_name]:
                self.keyword_classes[class_name].append(keyword)
                print(f"Keyword '{keyword}' added to class '{class_name}'.")
            else:
                print(f"Keyword '{keyword}' already exists in class '{class_name}'.")
        else:
            print(f"Class '{class_name}' does not exist.")

    def add_keyword_unit(self, keyword, unit):
        if unit in self.keyword_units:
            if keyword not in self.keyword_units[unit]:
                self.keyword_units[unit].append(keyword)
                print(f"Keyword '{keyword}' added to Unit '{unit}'.")
            else:
                print(f"Keyword '{keyword}' already exists in Unit '{unit}'.")
        else:
            print(f"Unit '{unit}' does not exist.")


    def remove_keyword(self, class_name, keyword):
        if class_name in self.keyword_classes:
            if keyword in self.keyword_classes[class_name]:
                self.keyword_classes[class_name].remove(keyword)
                print(f"Keyword '{keyword}' removed from class '{class_name}'.")
            else:
                print(f"Keyword '{keyword}' does not exist in class '{class_name}'.")
        else:
            print(f"Class '{class_name}' does not exist.")

    def save_file(self, classification_data):
        if len(classification_data) != 0:
            path_components = os.path.normpath(self.input_folder).split(os.sep)
            if "label_input_folder" in path_components:
                target_index = path_components.index("label_input_folder")
            elif "data" in path_components:
                target_index = path_components.index("data")
            else:
                target_index = 0
            dataset_name = path_components[target_index + 1]

            classification_path_folder = os.path.join(self.classification_folder, dataset_name)
            os.makedirs(classification_path_folder, exist_ok=True)
            df_classifications = pd.DataFrame(classification_data)          
            df_classifications.to_csv(os.path.join(classification_path_folder, "classifications.csv"), index=False)
            
            # Save keywords used for classes and units
            with open(os.path.join(classification_path_folder, 'used_classes.txt'), 'w') as file:
                file.write("self.keyword_units:\n")
                pprint.pprint(self.keyword_units, stream=file)
                file.write("\nself.keyword_classes:\n")
                pprint.pprint(self.keyword_classes, stream=file)

            with open(os.path.join(classification_path_folder, 'used_keyword_units.pickle'), 'wb') as file:
                pickle.dump(self.keyword_units, file)
            with open(os.path.join(classification_path_folder, 'used_keyword_classes.pickle'), 'wb') as file:
                pickle.dump(self.keyword_classes, file)
            
    def report(self):
        """
        Generates a report of suggested classes and units for headers in CSV files within the input folder.

        Returns:
            None
        """
        
        def calculate_widths(headers, class_suggestions, unit_suggestions):
            max_header_length = max(len(header) for header in headers)
            max_class_length = max(len(str(class_suggestion)) for class_suggestion in class_suggestions)
            max_unit_length = max(len(str(unit_suggestion)) for unit_suggestion in unit_suggestions)
            return max_header_length, max_class_length, max_unit_length

        all_headers = []
        all_class_suggestions = []
        all_unit_suggestions = []

        for root, _, files in os.walk(os.path.normpath(self.input_folder)):
            for filename in files:
                file_path = os.path.join(root, filename)
                if file_path.endswith(".csv"):
                    df = pd.read_csv(file_path)
                    headers = df.columns
                    for header in headers:
                        class_suggested, unit_suggested = self.suggest_class(header)
                        all_headers.append(header)
                        all_class_suggestions.append(class_suggested)
                        all_unit_suggestions.append(unit_suggested)

        max_header_length, max_class_length, max_unit_length = calculate_widths(all_headers, all_class_suggestions, all_unit_suggestions)
        header_width = max(20, max_header_length)
        class_width = max(20, max_class_length)
        unit_width = max(20, max_unit_length)

        for root, _, files in os.walk(os.path.normpath(self.input_folder)):
            print(f"Scanning folder: {root}")
            for filename in files:
                file_path = os.path.join(root, filename)
                if file_path.endswith(".csv"):
                    df = pd.read_csv(file_path)
                    headers = df.columns
                    print(f"{'Header':<{header_width}} | {'Suggested Class':<{class_width}} | {'Suggested Unit':<{unit_width}}")
                    print("-" * (header_width + class_width + unit_width + 6))
                    for header in headers:
                        class_suggested, unit_suggested = self.suggest_class(header)
                        class_suggested = str(class_suggested) if class_suggested is not None else "None"
                        unit_suggested = str(unit_suggested) if unit_suggested is not None else "None"
                        print(f"{header:<{header_width}} | {class_suggested:<{class_width}} | {unit_suggested:<{unit_width}}")
                    print("\n" + "=" * (header_width + class_width + unit_width + 6) + "\n")



def berkeley_get_units(path_to_units, path_to_data):
    """
    Retrieves the units for each column in the given units file and maps them to the corresponding headers in the data files.
    
    Args:
        path_to_units (str): The file path to the units file.
        path_to_data (str): The directory path containing the data files.
    """

    df = pd.read_excel(path_to_units)
    df_lower = df.map(lambda x: x.lower() if isinstance(x, str) else x)
    header_and_units = dict(zip(df_lower["Column name"], df_lower["Unit"]))
    sunit = header_and_units.pop("lig_s +")
    header_and_units["lig_s"] = sunit
    #print(header_and_units)

    specific_headers = list()
    for filename in os.listdir(path_to_data):
        if filename.endswith(".csv") and (("zone" in filename) or ("uft" in filename)):
            file_path = os.path.join(path_to_data, filename)
            df = pd.read_csv(file_path)
            for header in df.columns:
                if ("zone" in header) or ("cerc" in header):
                    specific_headers.append(header.lower())
    #print(specific_headers)

    
    specific_mapping = dict()
    for header in specific_headers:
        parts = header.split("_")
        number_index = int()
        if parts[0] == "cerc":
            number_index = 2
        else:
            number_index = 1
        number = parts[number_index]
        parts[number_index] = "*"
        new_header = "_".join(parts)

        if new_header in specific_mapping.keys():
            specific_mapping[new_header].append(number)
        else:
            specific_mapping[new_header] = [number]

    expanded_dict = dict()
    for key, value in header_and_units.items():
        if '*' in key and '**' in key:
            new_key = key.replace('**', '@')
            new_key = new_key.replace('*', '{}')

            for num in range(1, 5):
                padded_num = '{:03d}'.format(num)
                combinations = itertools.product([padded_num], ['gnd_lvl', 'lvl2'])
                for comb in combinations:
                    new_key_combined = new_key.format(comb[0])
                    new_key_combined = new_key_combined.replace('@', comb[1])
                    expanded_dict[new_key_combined] = 'none' if value == '/' else value

        elif '*' in key:
            if key in specific_mapping.keys():
                unit = header_and_units[key]
                for index in specific_mapping[key]:
                    parts = key.split("_")
                    if parts[0] == "cerc":
                        number_index = 2
                    else:
                        number_index = 1
                    parts[number_index] = index
                    header = "_".join(parts) 
                    expanded_dict[header] = 'none' if value == '/' else unit
            else:
                expanded_keys = [key.replace('*', str(i).zfill(3)) for i in range(1, 5)]
                for expanded_key in expanded_keys:
                    expanded_dict[expanded_key] = 'none' if value == '/' else value
        else:
            expanded_dict[key] = 'none' if value == '/' else value
    #print(expanded_dict)

    reversed_dict = {}

    for header, unit in expanded_dict.items():
        true_unit = sunit
        if unit == '%':
            true_unit = 'percent'
        elif unit == "kw":
            true_unit = "kW"
        elif unit == "w/m2":
            true_unit = "W/m²"
        elif unit == "°c":
            true_unit = "°C"
        elif unit == "°f":
            true_unit = "°F"
        else:
            true_unit = unit

        if true_unit in reversed_dict:
            reversed_dict[true_unit].append(header)
        else:
            reversed_dict[true_unit] = [header]
    reversed_dict["unknown"] = ["unnamed"]
    reversed_dict["none"].append("date")

    with open(os.path.join(os.path.dirname(path_to_units), 'headers.txt'), 'w') as f:
        pprint.pprint(reversed_dict, stream=f)

    with open(os.path.join(os.path.dirname(path_to_units), 'headers.pickle'), 'wb') as f:
        pickle.dump(reversed_dict, f)


def process_Smart_Building_csv_files(input_directory, output_directory):   # for Smart Building Indoor Environmental Dataset
    """
        Process Smart Building CSV files from the given input directory and save the processed data to separate CSV files in the output directory.

        Args:
        input_directory (str): The path to the directory containing the input CSV files.
        output_directory (str): The path to the directory where the processed CSV files will be saved.

        Returns:
            None
        """    
    os.makedirs(output_directory, exist_ok=True)

    dfs = []
    for filename in os.listdir(input_directory):
        if filename.endswith('.csv'):
            file_path = os.path.join(input_directory, filename)
            df = pd.read_csv(file_path)
            dfs.append(df)
    df = pd.concat(dfs)

    df = df.groupby(['DeviceId', 'Time', 'Sensor'])['Value'].first().unstack()

    # Write each device's data to a separate csv file
    for device_id, data in df.groupby(level=0):
        data.index = data.index.droplevel(0)
        data.sort_index(inplace=True)
        
        output_file_path = os.path.join(output_directory, f'{device_id}.csv')
        data.to_csv(output_file_path, index_label='Time')

# saves each sheet in the excel file as a separate csv file (for Belgium HVAC data simulation)
def Belgium_excel_to_csv(excel_file_path, output_dir):
    """
    Converts an Excel file to CSV format and saves each sheet as a separate CSV file.
    
    Args:
        excel_file_path (str): The path to the Excel file.
        output_dir (str): The directory where the CSV files will be saved.
    """
    
    os.makedirs(output_dir, exist_ok=True)

    xls = pd.ExcelFile(excel_file_path)

    for sheet_name in xls.sheet_names:
        if sheet_name == "description": 
            continue
        df = pd.read_excel(xls, sheet_name)
        
        csv_file_name = f"{sheet_name}.csv"
        csv_file_path = os.path.join(output_dir, csv_file_name)
        
        df.to_csv(csv_file_path, index=False)
        print(f"Sheet '{sheet_name}' has been saved as '{csv_file_path}'.")

def load_dict_from_file(file_path): # to load dict from pickle files (pickles files of the used keywords are saved for each labelled dataset)
    with open(file_path, 'rb') as f:
        return pickle.load(f)
    

# To be used for pre-defining keywords for fast labelling
# could be saved as json instead of changing it here
keyword_units = {
    "sec": ["(s)", "(sec)", "[s]", "[sec]"],
    "min": ["(min)", "(m)", "[min]", "[m]"],
    "hour": ["(h)", "(hour)", "[h]", "[hour]"],
    "day": ["(d)", "(day)", "[d]", "[day]"],
    "week": ["(w)", "(week)", "[w]", "[week]"],
    "month": ["(month)", "(m)", "[month]", "[m]"],
    "year": ["(y)", "(year)", "[y]", "[year]"],

    "°C": ["(degc)", "[degC]", "[°C]", "[celsius]"],
    "°F": ["(degf)", "[degF]", "[°F]"],
    "K": ["(kelvin)", "[kelvin]"],
    
    "Pa": ["(pa)", "[Pa]"],
    "kPa": ["(kpa)", "[kPa]"],
    "hPa": ["(hpa)", "[hPa]"],
    "bar": ["(bar)", "[bar]"],
    "psi": ["(psi)", "[psi]"],

    "W": ["(w)", "[w]", "[W]"],
    "kW": ["(kw)", "[kw]", "[kW]"],
    "mbtuph": ["(mbtuph)", "[mbtuph]"],

    "joule": ["[j]", "[J]"],

    "Wh": ["(wh)", "[Wh]"],
    "kWh": ["(kwh)", "[kWh]", "TokWh", "FCUkWH"],

    "lux": ["(lux)", "[lux]"],
    "lumen": ["(lm)", "[lm]"],
    "W/m²": ["(w/m2)", "[w/m2]", "[W/m²]"],

    "ppm": ["(ppm)", "[ppm]"],
    "ppb": ["(ppb)", "[ppb]"],
    "mu_g/m3" : ["(mu_g/m3)", "[mu_g/m3]"],

    "db": ["(db)", "[db]", "[dba]"],
    "l/min": ["(l/min)", "[l/min]"],
    "cfm": ["(cfm)", "[cfm]"],

    "percent": ["(%)", "(rh%)", "[rh%]", "[percent]", "[%]"],
    "binary": ["(0/1)", "[binary]"],
    "Hz": ["(hz)", "[Hz]"],
    "Degree" : ["(deg)", "[Degree]"],
    "m/s" : ["(m/s)", "[m/s]"],
    
    "m3/h" : ["(cmh)", "[cmh]"],

    "none": ["none", "date", "[none]", "[date]", "number"],
    "unknown": ["unknown", "unnamed", "timestamp"],
}


keyword_classes = {
    'time': ['date', 'time', "Datetime", "datetime", "Time"],
    
    'temp': [],
    'temp_in': ['temp_in', 'indoor_temperature', 'inside_temp'],
    'temp_out': ['temp_out', "dry_bulb_temp"],
    'temp_water': [],
    'temp_util': [],
    'temp_setpoint' : [],

    'pressure': ['pressure', 'barometer'],
    'wind_direction' : ["wind_direction"],
    'wind_speed' : ["wind_speed", "wind_speed_avg", "wind_speed_max", "wind_speed_min"],

    'light': [],
    'light_irradiance': ["global_horizontal_solar_radiation"],
    'light_luminosity': [],
    'light_lux' : ["lux"],

    'aq': [],
    'aq_hum': ['humidity'],
    'aq_co2': ['co2', 'carbon_dioxide'],
    'aq_voc': ['voc', 'volatile_organic_compound'],
    'aq_particle': ['particle', 'pm25', 'pm3', 'particulate_matter', "mu_g/m3"],

    'counter': [],
    'counter_electricity': [],
    'counter_heating': [],
    'counter_cooling': [],

    'pc': [],
    'pc_light': [],
    'pc_hvac': [],
    'pc_pv': [],

    'switch': [],
    'switch_ac': [],
    'switch_light': [],

    'open_windoor': [],
    'noise': ['noise', 'sound'],
    'occupancy_count': ["[occ]"],
    'flow_water': [],
    'flow_air': [],
    'fan_speed' : ["fan_spd"],

    'percent': [],
    'percent_valve': [],
    'percent_fan': [],

    'none': [],
    'bin': ["unnamed"]
}

def main():
    # Usage
    ### Define input and output folders
    data_path = "data/"
    # Only defined for shorter paths:
    input_folders = {"Thai": "label_input_folder/Thailand office building", "Berkeley": "label_input_folder/California office Berkeley/5951008/Building_59/Bldg59_clean data", \
                    "Smart": "label_input_folder/Smart Building Indoor Environmental Dataset/merged_csv", "Belgium": "label_input_folder/Belgium HVAC data simulation/4721415", \
                    "ROBOD": "label_input_folder/ROBOD occupancy/ROBOD, room-level occupancy and building operation dataset"}

    # Selects one dataset: "Thai"
    input_folder = os.path.join(data_path, input_folders["Thai"])

    output_folder = data_path + "label_output_folder" # 'data/label_output_folder'
    classification_folder = output_folder # 'data/label_output_folder'

    
    datasets = {"Thai": "Thailand office building", "Berkeley": "California office Berkeley", \
                "Smart": "Smart Building Indoor Environmental Dataset", "Belgium": "Belgium HVAC data simulation", \
                    "ROBOD": "ROBOD occupancy"}
    # dataset_name = datasets["Thai"]

    ### load dict with pickle files:
    # keyword_units = load_dict_from_file(os.path.join(output_folder, dataset_name, "used_keyword_units.pickle"))
    # keyword_classes = load_dict_from_file(os.path.join(output_folder, dataset_name, "used_keyword_classes.pickle"))


    ### starting_report shows report and exits the program
    # classifier = DataClassifier(input_folder, output_folder, classification_folder, keyword_units = keyword_units, keyword_classes = keyword_classes, starting_report = True)


    ### To process a single dataset (use keyword dict from above or load from pickle files or none for default template saved as json in data/init_keywords/)
    classifier = DataClassifier(input_folder, output_folder, classification_folder, keyword_units = keyword_units, keyword_classes = keyword_classes, starting_report = False)
    classifier.process_files(export_renamed_data = True)


    ### To process all datasets (was only used to share labelled dataset without having to upload the data (with this you only need to share the pickles files))
    # for input_folder, dataset_n in zip(input_folders, datasets):
    #     print(f"Processing {input_folder}")
    #     dataset_name = datasets[dataset_n]
    #     keyword_units = load_dict_from_file(os.path.join(output_folder, dataset_name, "used_keyword_units.pickle"))
    #     keyword_classes = load_dict_from_file(os.path.join(output_folder, dataset_name, "used_keyword_classes.pickle"))
    #     t_input_folder = os.path.join(data_path, input_folders[input_folder])
        
    #     classifier = DataClassifier(t_input_folder, output_folder, classification_folder, keyword_units = keyword_units, keyword_classes = keyword_classes, starting_report = False, skip_all=True)
    #     x = classifier.process_files(export_renamed_data = True)


    ### To process specific datasets beforehand (only needed for the first time; explained in labelling_usage.ipynb)
    # berkeley_get_units('data/label_input_folder/California office Berkeley/5951008/data_description_table_3year_clean_data.xlsx', 'data/label_input_folder/California office Berkeley/5951008/Building_59/Bldg59_clean data')
    # process_Smart_Building_csv_files("data/label_input_folder/Smart Building Indoor Environmental Dataset/files_csv", "data/label_input_folder/Smart Building Indoor Environmental Dataset/merged_csv/")
    # Belgium_excel_to_csv("data/label_input_folder/Belgium HVAC data simulation/4721415/Dataset simulations.xlsx", "data/label_input_folder/Belgium HVAC data simulation/4721415/")

if __name__ == "__main__":
    main()
