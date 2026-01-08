import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.stats import entropy, kurtosis, skew
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
import os
import pickle
import copy
from statsmodels.tsa.seasonal import seasonal_decompose
import matplotlib.pyplot as plt
import pycatch22


class Preprocessing(BaseEstimator, TransformerMixin):
    '''Preprocesses data by handling NaN values and splitting it into single column segments
    
    Args:
        cleanup_method (str, optional): Method to clean up NaN values. Options include 'drop', 'ffill', 'interpolate_poly', 'interpolate_time', 
                                        'smart_ffill(not implemented)', and 'mixed(not implemented)'. Defaults to 'drop'.
            drop: Drops rows with NaN values.
            ffill: Forward fills NaN values.
            interpolate_poly/time: Estimates missing values in a dataset using known surrounding values.
                time: weights the values based on the time between the values (e.g. values of nans tend to be closer to the time nearest value)   
            fill_limit: maximum number of consecutive missing values to fill
            verbose: print information about the preprocessing steps (0/(>)1)
            polynomial_order: order of the polynomial for the interpolate_poly and interpolate_time methods
        verbose (int, optional): Verbosity level. If greater than 0, prints additional information during processing. Defaults to 0.
        polynomial_order (int, optional): Order of the polynomial for polynomial interpolation. Used when cleanup_method is 'interpolate_poly' or 'interpolate_time'. Defaults to 3.
        fill_limit (int, optional): Maximum number of consecutive NaNs to fill when using forward fill ('ffill') or interpolation methods. Defaults to 5.
    '''
    def __init__(self, cleanup_method = 'drop', verbose = 0, polynomial_order = 3, fill_limit = 5) -> None:
        self.cleanup_method = cleanup_method
        self.verbose = verbose
        self.polynomial_order = polynomial_order
        self.fill_limit = fill_limit

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        processed_data = []
        X = copy.deepcopy(X)
        
        if self.verbose > 0:
            print(f"Cleanup data mode: {self.cleanup_method}")
        
        for data in X:
            df = data['col_data']

            if df.empty:
                continue

            parent_class = data['col_class']

            if parent_class == 'bin':
                continue

            if ((df == 0) | pd.isna(df)).mean() >= 0.9: # drop columns with more than 90% missing values
                if self.verbose > 0: 
                    print(f"Dropping {data['col_name']} due to > 90% missing values")
                continue
            
            
            ### Data Cleanup Mode ###
            if self.cleanup_method == "drop":
                df = df.dropna()
            elif self.cleanup_method == "ffill":
                df = df.ffill(limit=self.fill_limit)
                df = df.dropna()

            
            # NO DATA LEAKAGE due to interpolate as long as within-column data is never split into training/test parts!
            elif self.cleanup_method == "interpolate_poly":
                np_array = df.dropna().values
                discrete_data = np.all(np.floor(np_array) == np_array) # check if values are discreet 
                
                if discrete_data: 
                    df = (df.interpolate('polynomial', order = self.polynomial_order, limit = self.fill_limit)).round(0) # only integer values (ignoring nans)
                else: 
                    df = df.interpolate('polynomial', order = self.polynomial_order) # continuous values
                
                
            elif self.cleanup_method == "interpolate_time":
                np_array = df.dropna().values
                discrete_data = np.all(np.floor(np_array) == np_array)
                
                if discrete_data: 
                    df = (df.interpolate('time', limit = self.fill_limit)).round(0) # only integer values (ignoring nans)
                else: 
                    df = df.interpolate('time', order = self.polynomial_order) # continuous values
            
            elif self.cleanup_method == "smart_ffill":
                #assess sampling rate and wether its dynamic or static data
                #TODO: implement
                raise ("Not implemented YET")
            
            elif self.cleanup_method == 'mixed':
                
                # TODO
                raise ("Not implemented YET")
            # Add more cleanup modes here..
            
            else: 
                if (self.cleanup_method is not None) or (self.cleanup_method not in ['none', 'None']):
                    raise ValueError("Unknown cleanup method")

            data['col_data'] = df
            processed_data.append(data)
        return processed_data
    
class DataExport(BaseEstimator, TransformerMixin):
    '''Exports the data to a file
    
    Args:
        path (str): Path to save the data to
    '''
    def __init__(self, path) -> None:
        self.path = path
        pass

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        X.to_csv(self.path)
        print(f"Data saved to {self.path}")
        return X

class Debugger(BaseEstimator, TransformerMixin):
    '''Debugging transformer to print the data
    
    Args:
        mode (str, optional): Mode to either save or load the data. None is used to save data only in memory. Defaults to None.
        path (str, optional): Path to save or load the data. Defaults to None.
    '''
    def __init__(self, mode = None, path = None) -> None:
        self.mode = mode
        self.path = path

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        self.X = copy.deepcopy(X)
        if self.mode:
            if self.path is None:
                print("Please provide a path to load or save the data.")
                return X
            
            if self.mode == 'save':
                name, ext = os.path.splitext(os.path.basename(self.path))
                path_to_dir = os.path.dirname(self.path)
                if ext and ext != '.pickle':
                    print('Data will be saved as pickle no extension needed')
                with open(os.path.join(path_to_dir, f'{name}.pickle'), 'wb') as f:
                    pickle.dump(X, f)
                print(f"Data saved to {self.path}")
            
            elif self.mode == 'load':
                name, ext = os.path.splitext(os.path.basename(self.path))
                if ext == '':
                    self.path = self.path + '.pickle'
                try:
                    with open(self.path, 'rb') as f:
                        X = pickle.load(f)
                        print(f"Data loaded from {self.path}")
                except FileNotFoundError:
                    print(f"File not found: {self.path}")
                    return X
                except Exception as e:
                    print(f"Error loading data: {e}")
                    return X
                else:
                    print("Please provide a path with a name without extension.")
            else:
                print("Invalid load_data parameter. Please use 'save' or 'load'.")
        elif self.path is not None:
            print("Invalid load_data parameter. Please use 'save' or 'load'.")
        return X
    
class Time_Splitter(BaseEstimator, TransformerMixin):
    """
    Resamples and groups time series data into chunks of specified size based on the datetime index.

    Can split time series into weekly, daily, or custom segments. Weekly segmentation can be configured 
    to always start on a Monday, which helps preserve the intrinsic weekly cycle of the time series data. 
    This is useful for ensuring that segments align with expected weekly patterns.
    It's recommended to set filters to filter out segments with wrong sizes due to missing values!

    Args:
        grouping_mode (str, optional): The mode to group data by, such as 'D' for daily or 'W' for weekly. Defaults to "D".
        time_offset (str, optional): Time offset to shift the start of the grouping window (e.g., "1h" for starting at 1am instead of midnight). Defaults to "0h".
        filter_threshold (int/str, optional): The number of expected data points per group (e.g., 24 or "D" for daily data, 168 or "W" for weekly). 
            Recommended to set! If set, groups that don't meet the threshold will be filtered out. None does not filter incomplete segments. Defaults to None.
        nan_method (str, optional): Method to handle NaNs in the data; 'drop' removes them, 'ffill' forward fills with a limit of 2. Defaults to 'drop'.
        start_on_monday (bool, optional): If True, ensures grouping starts on a Monday when grouping weekly. Useful to preserve weekly cycles. Defaults to False.
        remove_empty_segments (bool, optional): If True, removes segments that are empty after filtering; useful for detecting gaps in the time series data. Defaults to False.
    """
    def __init__(self, grouping_mode = "D", time_offset = "0h", filter_threshold = None, nan_method = 'drop', start_on_monday = False, remove_empty_segments = False):
        self.nan_method = nan_method
        self.remove_empty_segments = remove_empty_segments # remove segments that are empty after filtering. useful to turn off to detect gaps!!
        self.offset = time_offset
        self.grouping_mode = grouping_mode
        self.start_on_monday = start_on_monday
        self.filter = filter_threshold # set e.g to amount of hours you want to have in a group, e.g. 24 for a day, 168 for week. Set None to accept incomplete days
        
        if self.filter == "D": self.filter = 24
        elif self.filter == "W": self.filter = 168
        
    # X input is [{id, name, len, unit, cls, "col_data" : pd.Series}]
    # timestamp_time               voc [ppb]_aq_voc
    # 2021-09-06 23:00:00+07:00    20.000000
    # 2021-09-06 23:05:00+07:00    20.000000
    # 2021-09-06 23:10:00+07:00    20.000000
    
    # Output should be like: [{id, name, len, unit, cls, "col_data" : pd.Series(numpy.ndarray)}]
    # X[0]["col_data"]:
    # 0    [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20....
    # 1    [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20....
    # ..

    def fit(self, X, y = None):
        return self
        
    def transform(self, X, y=None):
        for data_idx, col_dict in enumerate(X):
            data = col_dict["col_data"]
            tz_naive_data = data.tz_localize(None)  # remove timezone information
            
            # Resample data to hourly and drop NaNs
            tz_naive_data = tz_naive_data.resample("h").first()

            # simple nan handling
            if self.nan_method is not None:
                if self.nan_method == "drop":
                    tz_naive_data.dropna(inplace=True)
                elif self.nan_method == "ffill":
                    tz_naive_data.ffill(inplace=True, limit = 2)
                    tz_naive_data.dropna(inplace=True)

            tz_naive_data.dropna(inplace=True)
            origin = "start_day"
            first_timestamp = tz_naive_data.index.min()
            
            if self.start_on_monday & (first_timestamp.dayofweek != 0): # 0 is Monday
                # Get most recent Monday before this timestamp and add 7 days timedelta
                first_monday = first_timestamp - pd.Timedelta(days=first_timestamp.dayofweek - 7) # - (-7) to forward to next week
                origin = first_monday
            
            #this grouped data would be daily or weekly data according to mode
            timeframe_grouped_data = tz_naive_data.resample(self.grouping_mode, group_keys=True, origin=origin, offset=self.offset).apply(lambda x: x)
            
            # Group by uppermost index
            full_days = timeframe_grouped_data.groupby(level=0)
            
            # Convert to list of values for each group
            if self.filter is not None:
                dropped_values = 0
                for _, group in full_days:
                    if len(group) == self.filter:
                        col_dict["col_data"] = group.values
                    else:
                        dropped_values += (len(group.values))

                if len(group) == 0:
                    print(f"Warning: No data left in column: {col_dict['col_name']} in {col_dict['col_id']} Removing..\n" +
                          "Check if data can provide enough continuous values for the filter threshold.")
                    
                    X.remove(data_idx)
                
                # report if high percentage is dropped due to filter settings
                elif dropped_values > 0.15 * len(tz_naive_data):
                    percent_dropped = (dropped_values/len(tz_naive_data))*100
                    print(f"Warning: {round(percent_dropped, 1)}% of data was dropped in column: ", col_dict["col_name"])
                
                list_of_sequences = [group.values for _, group in full_days if (len(group) == self.filter)]
                
                if self.remove_empty_segments:
                    list_of_sequences = [sequence for sequence in list_of_sequences if len(sequence) > 0] # remove empty sequences

                col_dict["col_data"] = list_of_sequences
            else: # no filtering
                col_dict["col_data"] = [group.values for _, group in full_days]

        return X
    


class FeatureExtraction(BaseEstimator, TransformerMixin):
    """
    Extracts features from time series data in different modes and supports multiple approaches to calculate a variety of features.

    Args:
        mode (str, optional): Sets the mode for feature extraction. Available options include:
        'default': Extracts daily features for each segment without distinction between weekdays and weekends.\
              This mode calculates all implemented features for each segment, regardless of the segment size.
        'weekday_avg_weekend_avg': Calculates average features separately for weekdays and weekends within each\
              weekly segment. It averages features across all weekdays and all weekends, resulting in two sets of\
              features (n*2 features).
        'weekday_avg_weekend_diff': Calculates average features for weekdays and computes the difference\
              between these and the average features of weekends. This results in a combination of weekday averages\
              and weekday-weekend differences (n+k features).
        'fullweek_weekend_diff': Averages all 7 days of features and computes differences between\
              certain features of weekdays and weekends, providing a combined set of features representing the\
              full week and differences between weekdays and weekends (n+k features).
        'pycatch22': Utilises the `pycatch22` library to calculate a comprehensive set of 22 features for each\
              segment, leveraging advanced time series analysis techniques. This mode provides specialised and robust\
              feature extraction.
        
    Features:
        The class initially calculates the full difference of each column for efficient computation and to avoid the\
        first value being NaN. This ensures that the first element is not missing, as the model always has access to\
        the full time-series columns, thus preventing data leakage issues unless a train-test split occurs within a
        column.

    Additional Notes:
        For modes involving weekdays and weekends, such as 'weekday_avg_weekend_avg', 'weekday_avg_weekend_diff', and 
            'fullweek_weekend_diff', segments must always start on a Monday to ensure consistent grouping by 
            weekdays and weekends.
        The 'pycatch22' mode requires the `pycatch22` library, which offers specialised and robust feature extraction 
            capabilities tailored for time series data.

    Returns:
        A DataFrame with extracted features for each segment, including both basic statistical measures and more 
          complex time series characteristics like trend, seasonality, and autocorrelation.
    """
    def __init__(self, mode = None):
        self.mode = mode
        self.epsilon = 1e-6
        
        self.WEEKDAY_PREFIX = "wkday_"
        self.WEEKEND_PREFIX = "wkend_"

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        features = []

        for data in X:
            segments = data['col_data']
            
            base_features = {
                'header': data['col_name'],
                'class': data['col_class'],
                'id': data['col_id'],
                'dataset-id': data['dataset_id'],
                'unit': data['col_unit']
            }

            if len(segments) == 0:
                continue # skip empty columns
            
            segment_diffs = self.calculate_segment_diffs(segments)
            
            for segment, segment_diff in zip(segments, segment_diffs):
                if self.mode in ["default"]: # does not separate weekdays and weekend data, no need to do an extra loop over days
                    segment_dict = self.calculate_default_features(segment, segment_diff)
                    features.append({**base_features, **segment_dict})
                
                elif self.mode in ["fullweek_weekend_diff", "weekday_avg_weekend_diff", "weekday_avg_weekend_avg"]:                    
                    combined_features = self.week_weekend_features(segment, segment_diff, feature_set = "default", compare_modes=False)
                    features.append({**base_features, **combined_features})

                elif self.mode == "pycatch22":
                    segment_dict = self.pycatch22_features(segment, segment_diff, prefix = "")
                    features.append({**base_features, **segment_dict})
                    
                elif self.mode in ["py22_weekday_avg_weekend_avg"]: # removed "py22_fullweek_weekend_diff", "py22_weekday_avg_weekend_diff", 
                    combined_features = self.week_weekend_features(segment, segment_diff, feature_set = "pycatch22", compare_modes=False)
                    features.append({**base_features, **combined_features})
                    
                elif self.mode == "all_weekly_combinations":
                    
                    raise NotImplementedError("Not implemented yet")
                    
                    all_combined_features = self.week_weekend_features(segment, segment_diff, compare_modes=True) #returns ALL modes of week features
                    weekly_only_features = self.calculate_default_features(segment, segment_diff) # simple weekly features
                    
                    all_catch22_features = pycatch22.catch22_all(segment) 
                    segment_dict = dict()
                    for name, value in zip(all_catch22_features["names"], all_catch22_features["values"]):
                        segment_dict[name] = np.nan_to_num(value, nan=0.0)
                    weekly_catch22_features = segment_dict
                    
                    # TODO for comparison, implement concurrent extraction of all
                    
                else: 
                    raise NotImplementedError(f"Your specified mode {self.mode} is not implemented.")
            
            features_df = pd.DataFrame(features) # features is list of ALL segment's feature_dicts
            features_df.set_index('header', inplace=True)
        return features_df

    def pycatch22_features(self, segment, segment_diff, prefix = ""):
        all_catch22_features = pycatch22.catch22_all(segment)
        segment_dict = dict()
        for name, value in zip(all_catch22_features["names"], all_catch22_features["values"]):
            segment_dict[prefix + name] = np.nan_to_num(value, nan=0.0)
        return segment_dict

    def week_weekend_features(self, segment, segment_diff, feature_set = "default", compare_modes = False):
        
        if feature_set == "default":
            feature_calc_function = self.calculate_default_features
        elif feature_set == "pycatch22":
            feature_calc_function = self.pycatch22_features
        else: raise NotImplementedError(f"Chosen feature calculation method not implemented {feature_set}")
        
        weekday_features = []
        weekend_features = []
        self.WEEKDAY_PREFIX = "wkday_"
        self.WEEKEND_PREFIX = "wkend_"

        for idx in range(0, len(segment), 24): 
            
            daily_segment = segment[idx:idx+24]
            daily_segment_diff = segment_diff[idx:idx+24]
            
            # TODO add holiday detection
            #per day calcs
            if idx <= 96: # 5 days
                # weekdays
                segment_dict = feature_calc_function(daily_segment, daily_segment_diff, prefix = self.WEEKDAY_PREFIX)
                weekday_features.append(segment_dict)
            else:
                # weekends
                segment_dict = feature_calc_function(daily_segment, daily_segment_diff, prefix = self.WEEKEND_PREFIX)
                weekend_features.append(segment_dict)
                
        # per week calcs
        weekday_feature_avg = pd.DataFrame(weekday_features).mean(axis=0).to_dict()
        weekend_feature_avg = (pd.DataFrame(weekend_features).mean(axis=0)).to_dict()
        total_features_df = pd.concat([pd.DataFrame(weekday_features), pd.DataFrame(weekend_features)])
        total_week_feature_avg = total_features_df.mean(axis=0).to_dict()

        # TODO check out seasonal decomposition features: 
        #trend_features = self.seasonal_decomposition(segment_diff, segment)

        if feature_set == "default":
            # use differences of features between weekdays and weekends as features instead of loading all features into model
            w_diff_percentual_difference = weekday_feature_avg[self.WEEKDAY_PREFIX +'percentual_difference'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'percentual_difference']
            w_diff_log_range = weekday_feature_avg[self.WEEKDAY_PREFIX + 'log_range'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'log_range']
            w_diff_max_index_sin = weekday_feature_avg[self.WEEKDAY_PREFIX + 'max_index_sin'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'max_index_sin']
            w_diff_max_index_cos = weekday_feature_avg[self.WEEKDAY_PREFIX + 'max_index_cos'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'max_index_cos']
            w_diff_min_index_sin = weekday_feature_avg[self.WEEKDAY_PREFIX + 'min_index_sin'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'min_index_sin']
            w_diff_min_index_cos = weekday_feature_avg[self.WEEKDAY_PREFIX + 'min_index_cos'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'min_index_cos']
            w_diff_max_diff_index_sin = weekday_feature_avg[self.WEEKDAY_PREFIX + 'max_diff_index_sin'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'max_diff_index_sin']
            w_diff_max_diff_index_cos = weekday_feature_avg[self.WEEKDAY_PREFIX + 'max_diff_index_cos'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'max_diff_index_cos']
            w_diff_min_diff_index_sin = weekday_feature_avg[self.WEEKDAY_PREFIX + 'min_diff_index_sin'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'min_diff_index_sin']
            w_diff_min_diff_index_cos = weekday_feature_avg[self.WEEKDAY_PREFIX + 'min_diff_index_cos'] - weekend_feature_avg[self.WEEKEND_PREFIX + 'min_diff_index_cos']
            
            diff_features = {
                "w_percentual_difference_diff" : w_diff_percentual_difference,
                "w_log_range_diff" : w_diff_log_range,
                "w_diff_max_index_sin" : w_diff_max_index_sin,
                "w_diff_max_index_cos" : w_diff_max_index_cos,
                "w_diff_min_index_sin" : w_diff_min_index_sin,
                "w_diff_min_index_cos" : w_diff_min_index_cos,
                "w_diff_max_diff_index_sin" : w_diff_max_diff_index_sin,
                "w_diff_max_diff_index_cos" : w_diff_max_diff_index_cos,
                "w_diff_min_diff_index_sin" : w_diff_min_diff_index_sin,
                "w_diff_min_diff_index_cos" : w_diff_min_diff_index_cos,
                # Feel free to add more feature differences that carries information of wether the timeseries is affected by weekend/weekday(/holiday)
                }
        
        # ! Here are several option on how to combine everything:
        # 0. only daily features
        # 1. only weekly features == default
        # 2. average of all weekday's daily features and average of daily weekend features (n*2 features) == "weekday_avg_weekend_avg"
        # 3. average of weekdays daily features and difference to certain features of weekend average (n+k) == "weekday_avg_weekend_diff"
        # 4. features of full week and difference from weekday to weekend in certain features (n+k) == "fullweek_weekend_diff"
        # 5. catch22 default
        # 6. catch22 weekdays_avg_weekend_avg
        
        
        if compare_modes:
            total_week_feature = feature_calc_function(segment, segment_diff, prefix = "fweek")
            return {"weekday_avg_weekend_avg": {**weekday_feature_avg, **weekend_feature_avg},
                    "weekday_avg_weekend_diff": {**weekday_feature_avg, **diff_features},
                    "fullweek_weekend_diff": {**total_week_feature, **diff_features}}
        
        elif self.mode.strip("py22_") == "weekday_avg_weekend_avg": # for both py22 and default features
            return {**weekday_feature_avg, **weekend_feature_avg}
        
        elif self.mode == "weekday_avg_weekend_diff":
            return {**weekday_feature_avg, **diff_features}
        
        elif self.mode == "fullweek_weekend_diff":
            total_week_feature = feature_calc_function(segment, segment_diff, prefix = "fweek")
            return {**total_week_feature, **diff_features}    
        else:
            raise NotImplementedError(f"Unhandled mode set {self.mode}")
        
        
    # TODO Explore benefit of seasonal decomposition features
    def seasonal_decomposition(self, weekly_segment, weekly_segment_diff, period = 24):
        # not correctly implemented yet - may not bring much improvement along weekday/weekend feature comparison,
        # since most information this may add is wether or not the data is dependent on human rhythms of the workweek.
    
        diff_decomposition = seasonal_decompose(weekly_segment_diff, model='additive', period=period) # for when timeseries is a counter
        diff_trend = decomposition.trend
        diff_seasonal = decomposition.seasonal
        diff_residual = decomposition.resid
        
        decomposition = seasonal_decompose(weekly_segment, model = 'additive', period = period)
        trend = decomposition.trend
        seasonal = decomposition.seasonal
        residual = decomposition.resid
        
        # return features of seasonal decomposition
        return {
            'w_seasonal_amp' : (seasonal.max() - seasonal.min()) / (seasonal.mean() + self.epsilon),
            'w_residual_var' : np.var(residual),
            # Add more seasonal decomposition features ..
        }
        
    def calculate_default_features(self, segment, segment_diff, prefix = ''):
        # one single segment can be day, week or any other timeframe
        # Only include numerical features that can be averaged!
        
        segment = np.array(segment)
        segment_diff = np.array(segment_diff)
        seg_abs_diff = np.abs(segment_diff)
        
        seg_mean = np.mean(segment)
        seg_min = np.min(segment)
        seg_max = np.max(segment)
        seg_std = np.std(segment)
        seg_diff = np.diff(segment)
        seg_median = np.median(segment)
        seg_abs = np.abs(segment)
        seg_var = np.var(segment)
        corr = np.correlate(segment, segment, mode='full')
        autocorr =corr[corr.size//2:]
        #sautocorr = np.log(autocorr + np.abs(np.min(autocorr)) + self.epsilon)
        
        # Cyclic encoding for indices
        max_index = np.argmax(segment)
        min_index = np.argmin(segment)
        max_diff_index = np.argmax(seg_abs_diff)
        min_diff_index = np.argmin(seg_abs_diff)
        
        max_index_sin = np.sin(2 * np.pi * max_index / len(segment))
        max_index_cos = np.cos(2 * np.pi * max_index / len(segment))
        min_index_sin = np.sin(2 * np.pi * min_index / len(segment))
        min_index_cos = np.cos(2 * np.pi * min_index / len(segment))
        max_diff_index_sin = np.sin(2 * np.pi * max_diff_index / len(segment))
        max_diff_index_cos = np.cos(2 * np.pi * max_diff_index / len(segment))
        min_diff_index_sin = np.sin(2 * np.pi * min_diff_index / len(segment))
        min_diff_index_cos = np.cos(2 * np.pi * min_diff_index / len(segment))
        
        # TODO: feature normalisation for max/min index features
        segment_dict = {
            prefix + 'rel_min_deviation': np.log(1 + abs(seg_min - seg_mean)) / (1 + np.log(1 + abs(seg_mean))),
            prefix + 'rel_max_deviation': np.log(1 + abs(seg_max - seg_mean)) / (1 + np.log(1 + abs(seg_mean))),
            prefix + 'percentual_difference': np.log(1 + abs(seg_max - seg_min)) / (1 + np.log(1 + abs(seg_mean))),
            prefix + 'log_range': np.log(1 + seg_max - seg_min),
            prefix + 'max_index_sin': max_index_sin,
            prefix + 'max_index_cos': max_index_cos,
            prefix + 'min_index_sin': min_index_sin,
            prefix + 'min_index_cos': min_index_cos,
            prefix + 'log_max_diff': np.log(1 + np.max(seg_abs_diff)),
            prefix + 'log_min_diff': np.log(1 + np.min(seg_abs_diff)),
            prefix + 'max_diff_index_sin': max_diff_index_sin,
            prefix + 'max_diff_index_cos': max_diff_index_cos,
            prefix + 'min_diff_index_sin': min_diff_index_sin,
            prefix + 'min_diff_index_cos': min_diff_index_cos,
            prefix + 'skew': skew(segment, bias=False) if seg_var > self.epsilon else 0,
            prefix + 'kurtosis': kurtosis(segment, bias=False) if seg_var > self.epsilon else 0,
            prefix + 'log_std': np.log(1 + seg_std),
            prefix + 'pos_gradients': np.all(seg_diff >= 0),
            prefix + 'all_positive': seg_min >= 0,
            prefix + 'autocorr_max': np.max(autocorr),
            prefix + 'autocorr_mean': np.mean(autocorr),
            prefix + 'rel_median_deviation': np.log(1 + abs(seg_median - seg_mean)) / (1 + np.log(1 + abs(seg_mean))),
            prefix + 'rel_iqr': np.log(1 + np.percentile(segment, 75) - np.percentile(segment, 25)) / (1 + np.log(1 + abs(seg_mean))),
            prefix + 'rel_entropy': entropy(seg_abs / np.sum(seg_abs)) / np.log(len(segment)) if np.sum(seg_abs) > 0 else 0,
            prefix + 'diff_changes': np.sum(np.abs(np.sign(seg_diff))),
        }

        return segment_dict


    def calculate_segment_diffs(self, col_data):
        # Concat all segment, calculate diff PER Segment. First value always excluded.
        # May introduce systematic error in case of incomplete data (e.g. not full 24hrs or 168 for weekly) due to gaps
        segment_amt = len(col_data)
        concatenated_segments = np.concatenate(col_data)
        full_diff = np.diff(concatenated_segments)
        split_diffs = np.array_split(full_diff, segment_amt)

        return split_diffs
    
class PCATransformer(BaseEstimator, TransformerMixin):
    '''Applies Principal Component Analysis (PCA) on the input data
    
    Args:
        n_components (int, optional): Number of components to keep. Defaults to None.
        svd_solver (str, optional): Solver to use for PCA. Options include 'auto', 'full', 'arpack', 'randomized'. Defaults to 'auto'.
        exclude_columns (list, optional): Columns to exclude from PCA. Defaults to None.
    '''
    def __init__(self, n_components = None, svd_solver = 'auto', exclude_columns = None):
        self.n_components = n_components
        self.exclude_columns = exclude_columns if exclude_columns else []
        self.pca = PCA(n_components = n_components, svd_solver = svd_solver) if n_components else None
        self.transformed_features = None
        self.cls = None
        self.labels = None
        self.features_to_transform = None

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        if self.pca:
            label_encoder = LabelEncoder()
            self.cls = label_encoder.fit_transform(np.array(X['class'].values))
            self.features_to_transform = X.drop(columns=self.exclude_columns)
            self.pca.fit(self.features_to_transform)
            self.transformed_features = self.pca.transform(self.features_to_transform)
            columns = [f'PC{i+1}' for i in range(self.transformed_features.shape[1])]
            pca_df = pd.DataFrame(self.transformed_features, columns=columns, index=X.index)
            # Concatenate PCA transformed features with the excluded columns
            transformed_df = pd.concat([X[self.exclude_columns], pca_df], axis=1)
            return transformed_df
        return X
    
    def plot_feature_importance(self, magnitude_threshold=0.1):
        """Plots the feature importance based on PCA components.

        Args:
            magnitude_threshold (float, optional): Threshold for displaying feature labels. Only features with a magnitude 
                                                   greater than this value will be labeled. Defaults to 0.1.
        """
        X_val = self.transformed_features
        score = X_val[:, 0:2]
        coeff = np.transpose(self.pca.components_[0:2, :])
        labels = self.features_to_transform.columns
        xs = score[:, 0]
        ys = score[:, 1]
        n = coeff.shape[0]
        scalex = 1.0 / (xs.max() - xs.min())
        scaley = 1.0 / (ys.max() - ys.min())
        plt.scatter(xs * scalex, ys * scaley, c=self.cls)
        
        for i in range(n):
            magnitude = np.sqrt(coeff[i, 0]**2 + coeff[i, 1]**2)
            if magnitude > magnitude_threshold:
                plt.arrow(0, 0, coeff[i, 0], coeff[i, 1], color='r', alpha=0.5)
                if labels is None:
                    plt.text(coeff[i, 0] * 1.15, coeff[i, 1] * 1.15, "Var" + str(i + 1), color='g', ha='center', va='center')
                else:
                    plt.text(coeff[i, 0] * 1.15, coeff[i, 1] * 1.15, labels[i], color='g', ha='center', va='center')
        
        plt.xlim(-1, 1)
        plt.ylim(-1, 1)
        plt.xlabel("PC{}".format(1))
        plt.ylabel("PC{}".format(2))
        plt.title("Feature Importance Plot")
        plt.grid()
        plt.show()
