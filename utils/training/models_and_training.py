#%%
import numpy as np
import pandas as pd
import mlflow
import matplotlib.pyplot as plt
import json
import os
import time

from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

from imblearn.under_sampling import EditedNearestNeighbours as enn, RandomUnderSampler, \
                                    CondensedNearestNeighbour as cnn


# Define custom Models here:
from tensorflow import keras
from keras.callbacks import EarlyStopping
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN, LSTM, GRU, Dropout, Input, InputLayer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


#%%##################### DEFINE MODELS ##############################

class LinearRegressionModel(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class RandomForestModel(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.model = RandomForestClassifier()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

# ! not tested
class RNNModel(BaseEstimator, TransformerMixin):
    def __init__(self, input_shape):
        self.model = Sequential([
            SimpleRNN(50, activation='relu', input_shape=input_shape),
            Dense(1, activation='sigmoid')
        ])
        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    def fit(self, X, y):
        self.model.fit(X, y, epochs=10, batch_size=32, verbose=0)
        return self

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype("int32")


# ! not tested
class LSTModel(BaseEstimator, ClassifierMixin):
    def __init__(self, epochs, batch_size):
        # super().__init__()
        self.model = None
        self.epochs = epochs
        self.batch_size = batch_size
        
    def fit(self, X, y):
        
        input_shape = (1, X.shape[1])
        X_train_reshaped = X.to_numpy().reshape(X.shape[0], 1, X.shape[1])
        num_classes = len(set(y))


        self.model = Sequential([
            Input(input_shape),
            LSTM(units=128),
            Dropout(0.2),
            Dense(units=32, activation='relu'),
            Dense(units=num_classes, activation='softmax')
        ])

        self.model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


        e_stop = EarlyStopping(monitor="val_accuracy", patience=5, verbose=1)
        #e_stop = EarlyStopping(monitor="val_loss", patience=5, verbose=1)


        self.fit_params = {
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'validation_split': 0.2,
            # Add other parameters as needed
        }
        
        self.model.fit(X_train_reshaped, y, epochs=self.fit_params['epochs'], batch_size=self.fit_params['batch_size'], \
                       validation_split=self.fit_params['validation_split'], callbacks=[e_stop])
        self.model.summary()
        return self

    def predict(self, X):
        # X_test_reshaped = X.to_numpy().reshape(X.shape[0], X.shape[1], 1)
        X_test_reshaped = X.to_numpy().reshape(X.shape[0], 1, X.shape[1])
        predictions = self.model.predict(X_test_reshaped)
        return np.argmax(predictions, axis=1)
    
    def __getattr__(self, name):
        return getattr(self.model, name)
    
    def model(self):
        return self.model
    
    def get_fit_params(self):
        return self.fit_params
    
# ! not tested
class DNNModel(BaseEstimator, TransformerMixin):
    def __init__(self, input_shape):
        self.model = Sequential([
            Dense(128, activation='relu', input_shape=input_shape),
            Dense(64, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    def fit(self, X, y):
        self.model.fit(X, y, epochs=10, batch_size=32, verbose=0)
        return self

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype("int32")

# ! not tested
class SNNModel(BaseEstimator, TransformerMixin):
    def __init__(self, input_shape):
        self.model = Sequential([
            Dense(128, activation='sigmoid', input_shape=input_shape),
            Dense(64, activation='sigmoid'),
            Dense(1, activation='sigmoid')
        ])
        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    def fit(self, X, y):
        self.model.fit(X, y, epochs=10, batch_size=32, verbose=0)
        return self

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype("int32")



#################################################################

class ModelTrainer(BaseEstimator, TransformerMixin):
    '''Custom Model Trainer to train a model on the training data and store the results
    in the pipeline for later use.
    
    Args:
        models (dict[str, object]): Dictionary containing the models to train.
        cross_val (bool, optional): Whether to perform cross-validation. Defaults to False.
    '''

    def __init__(self, models, cross_val = False):
        self.models = models
        self.cross_val = cross_val
        # TODO add Unit prediction

    def fit(self, X, y = None):
        return self

    def transform(self, X, y = None):
        train_data = X['train_data']
        test_data = X['test_data']
        X['models'] = dict()

        for model_name, model in self.models.items():
            print(f"Model: {model_name}")
            if self.cross_val:
                # Cross-validation for scoring
                #print("Performing cross-validation for scoring...")
                start_cv_score = time.time()
                cv_scores = cross_val_score(model, train_data['X'], train_data['y'], cv=5)
                end_cv_score = time.time()
                cv_score_time = end_cv_score - start_cv_score
                print(f"Cross-validation scoring time for {model_name}: {cv_score_time:.2f} seconds")
                print(f"CV Scores for {model_name}: {cv_scores}")
                mean_cv_score = np.mean(cv_scores)
                print(f"Mean CV Score for {model_name}: {mean_cv_score:.4f}")

                # Cross-validation for predictions (to simulate training)
                #print("Performing cross-validation for training simulation...")
                start_cv_train = time.time()
                y_pred_cv = cross_val_predict(model, train_data['X'], train_data['y'], cv=5)
                end_cv_train = time.time()
                cv_train_time = end_cv_train - start_cv_train
                print(f"Cross-validation predicting time for {model_name}: {cv_train_time:.2f} seconds")
                print("\n")

                # Store model and corss val results
                X['models'].update({
                    model_name: {'model': model,
                                'cv_scores': cv_scores,
                                'mean_cv_score': mean_cv_score,
                                'y_pred': y_pred_cv}
                })
            else:
                # Train model
                #print("Training..")
                start_train = time.time()
                model.fit(train_data['X'], train_data['y'])
                end_train = time.time()
                train_time = end_train - start_train
                print(f"Training time for {model_name}: {train_time:.2f} seconds")

                # Predict the test data
                #print("Predicting..")
                start_pred = time.time()
                y_pred = model.predict(test_data['X'])
                end_pred = time.time()
                pred_time = end_pred - start_pred
                print(f"Prediction time for {model_name}: {pred_time:.2f} seconds")
                print("\n")

                # Store model and results
                X['models'].update({
                    model_name: {'model': model,
                                'y_pred': y_pred}
                })


        print(f"used models: {str(X['models'].keys())}")
        return X
    
class DropFeatures(BaseEstimator, TransformerMixin):
    """
    Drops specified features, raw data, or custom columns from a DataFrame.

    Args:
        drop_all_features (bool): Drop all features except metadata and raw data.
        drop_raw_data (bool): Drop raw data columns matching '^val_\\d+$'.
        drop_columns (list of str): Drop specific columns if present.
    """
    
    def __init__(self, drop_all_features = False, drop_raw_data = False, drop_columns = None):
        '''
        class to drop all features or all raw datapoints (e.g. for lstm) optionally takes a list of features to drop () 
        args:
        drop_all_features bool to drop all features
        drop raw data bool to drop all raw data
        drop columns list of columns to drop 
        '''
        self.drop_all_features = drop_all_features
        self.drop_raw_data = drop_raw_data
        self.drop_columns = drop_columns

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        X_tf = X.copy()
        metadata_columns = ['id', 'dataset-id', 'class', 'unit']
        
        raw_cols = X_tf.filter(regex = '^val_\d+$').columns
        feature_cols = [col for col in X_tf.columns if col not in [*metadata_columns, *raw_cols]] # all cols that are not metadata or raw data
 
        # print(raw_cols)
 
        # Drop features
        if self.drop_all_features:
            X_tf.drop(columns=feature_cols, inplace=True)
            
        # Drop raw data
        if self.drop_raw_data:
            X_tf.drop(columns=raw_cols, inplace=True)
        
        # Drop drop_columns
        if (self.drop_columns is not None) & (isinstance(self.drop_columns, list)):
            X_tf.drop(columns= [col for col in self.drop_columns if col in X_tf.columns], inplace=True)
        # print(X_tf.head(20))
        return X_tf


    
class CustomTrainTestSplit(BaseEstimator, TransformerMixin):
    '''Custom Train-Test Splitter to avoid data leakage between train and test sets
    by making sure data from the same column id is not split between train and test sets.
    Does not split grouped by dataset id (data of the same dataset could be in train and test);

    Args:
        group_col (str, optional): The column used to group the data before splitting. Defaults to 'id'.
        test_size (float, optional): The proportion of the dataset to include in the test split. Defaults to 0.2.
        random_state (int, optional): The seed used by the random number generator. Defaults to 42.
        target (str, optional): The column name representing the target variable. Defaults to 'class'.
    '''
    
    def __init__(self, group_col='id', test_size=0.2, random_state=42, target='class'):
        self.group_col = group_col
        self.test_size = test_size
        self.random_state = random_state
        self.target = target

    def fit(self, X, y = None):
        return self

    def transform(self, X, y = None ):
        
        X.columns = X.columns.astype(str)
        
        ids = X['id']
        dataset_ids = X['dataset-id']
        y = X[self.target] # default target is 'class', use 'unit' for unit prediction
        
        # Define the groups by which to split
        groups = X[self.group_col].values
        X = X.drop(columns=['id', 'dataset-id', 'class', 'unit'])
        
        # GroupShuffleSplit does the group-aware splitting magic
        gss = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.random_state)

        # Split the data with respect to groups
        for train_idx, test_idx in gss.split(X, y, groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            ids_train, ids_test = ids.iloc[train_idx], ids.iloc[test_idx]
            dataset_ids_train, dataset_ids_test = dataset_ids.iloc[train_idx], dataset_ids.iloc[test_idx]

        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train)
        y_test_encoded = label_encoder.transform(y_test)

        train_data = {
            'X': X_train,
            'y': y_train_encoded,
            'ids': ids_train,
            'dataset_ids': dataset_ids_train
        }

        test_data = {
            'X': X_test,
            'y': y_test_encoded,
            'ids': ids_test,
            'dataset_ids': dataset_ids_test
        }

        X_reshaped = {'train_data': train_data, 'test_data': test_data, 'label_encoder': label_encoder}

        return X_reshaped
    
class UnderSampler(BaseEstimator, TransformerMixin):
    '''Undersample the data to balance the classes.

    Args:
        mode (object): Imblearn under sampling method.
        custom_sampling_strategy (str, optional): The custom sampling strategy. Options include 'upper' and 'balanced_ratio'. Defaults to None.
            upper: Undersample to defined threshold. (for RandomUnderSampler)
            balanced_ratio: Undersample to a balanced ratio. (for RandomUnderSampler)
                            balanced ratio example: if there are 4 classes the ideal ratio would be 0.25 for each class
                              the threshold here is used to adjust the balanced ratio: balanced_ratio * totel_samples * threshold
                                  so if you have 4 classes with 1000 total samples and you set the threshold to 0.7 because you want to downsample even further
                                  because e.g., you have 1 class with very few data points you would get 1000 * 0.25 * 0.7 = 175 samples for each class
        threshold (float or int, optional): The threshold for downsampling. Defaults to 0.4.
                                            for balanced ratio it is a float, for upper it is the maximum allowed amount of samples
    '''
    def __init__(self, mode, custom_sampling_strategy = None, threshold = 0.4) -> None:
        self.mode = mode
        self.custom_sampling_strategy = custom_sampling_strategy
        self.threshold = threshold

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        X_val = X['train_data']['X']
        y_val = X['train_data']['y']
        if self.custom_sampling_strategy:

            if isinstance(self.mode, RandomUnderSampler):
                # Get total samples and class counts
                total_samples = len(y_val)
                unique_numbers, counts = np.unique(y_val, return_counts=True)
                class_counts = dict(zip(unique_numbers, counts))

                balanced_ratio = 1/len(np.unique(y_val))

                if self.custom_sampling_strategy == 'balanced_ratio':
                    value_to_set = int(balanced_ratio * self.threshold * total_samples)
                classes_to_downsample = dict()
                for label, count in class_counts.items():
                    if self.custom_sampling_strategy == 'upper':
                        if count > self.threshold:
                            classes_to_downsample[label] = int(self.threshold)
                    elif self.custom_sampling_strategy == 'balanced_ratio':
                        if count / total_samples > balanced_ratio * self.threshold:
                            classes_to_downsample[label] = value_to_set
                self.mode.sampling_strategy = classes_to_downsample
                print(classes_to_downsample)

            
                

            elif isinstance(self.mode, cnn):
                # implement controlled undersampling 
                pass


        X_resampled, y_resampled = self.mode.fit_resample(X_val, y_val)
        X['train_data']['X'] = X_resampled
        X['train_data']['y'] = y_resampled
        return X
    

class ApplySmote(BaseEstimator, TransformerMixin):
    '''Apply SMOTE to balance the data
    
    Args:
        mode (object): Imblearn SMOTE method.
    '''
    def __init__(self, mode) -> None:
        self.mode = mode

    def fit(self, X, y = None):
        return self
    
    def transform(self, X, y = None):
        X_val = X['train_data']['X']
        y_val = X['train_data']['y']
        X_resampled, y_resampled = self.mode.fit_resample(X_val, y_val)
        X['train_data']['X'] = X_resampled
        X['train_data']['y'] = y_resampled
        return X

def DropData(data, threshold = 10):
    '''Drop data with too few samples
    
    Args:
        data (dict): The data dictionary
        threshold (int, optional): The minimum number of samples. Defaults to 10.
        
    Returns:
        df_filtered: The filtered dataframe
        unique_classes: The number of unique classes
    '''
    label_counts = data['class'].value_counts()
    classes_to_drop = label_counts[label_counts < threshold].index
    df_filtered = data[~data['class'].isin(classes_to_drop)]
    unique_classes = len(df_filtered['class'].unique())

    return df_filtered, unique_classes



class ModelEvaluator:
    """Evaluate models on test data and display the results. Can also log the results to MLflow.

    Args:
        data (dict): A dictionary containing train and test data, label encoder and model's predictions.
                     Example: 
                        data = {'train_data': {'X': X, 'y': y, 'ids': ids, 'dataset_ids': dataset_ids},
                        'test_data': {'X': X, 'y': y, 'ids': ids, 'dataset_ids': dataset_ids},
                        'label_encoder': label_encoder,
                        'models': {model_name: {model: model_object, y_pred: y_pred}}}
        scores_average (str, optional): The method used to calculate the scores. Defaults to 'weighted'.
    """
    def __init__(self, data, scores_average='weighted'):
        self.data = data
        self.metrics, self.model_names = self._get_metrics(scores_average)
    

    def _get_metrics(self, scores_average='weighted'):
        """Calculate and return metrics for each model in the data. Metrics are also stored in the data dictionary.

        Args:
            scores_average (str, optional): The method used to calculate the scores. Defaults to 'weighted'.

        Returns (tuple):
            metrics_list: A list containing two dictionaries of metrics. The first dictionary contains metrics
                          calculated using the aggregated predictions, while the second dictionary contains metrics
                          calculated using the segmented predictions.
            model_names: A list of model names. (in same order as each metrics_list)
        """
        # X_test = self.data['test_data']['X']
        y_test = self.data['test_data']['y']
        test_id = self.data['test_data']['ids']
        dataset_id = self.data['test_data']['dataset_ids']

        actual_df = pd.DataFrame({
                'id': test_id,
                'label': y_test,
                'dataset_id': dataset_id
            })
        
        # Since the data is segmented by TimeSplitter, the data is aggregated by the most frequent label
        actual_df = actual_df.groupby('id').agg(lambda x: x.mode()[0])
        
        self.data["actual_df"] = actual_df
        
        model_names = list()

        # Metrics for aggregated data and segmented data are stored for displaying plots
        metrics = {
            'Accuracy': [],
            'Precision': [],
            'Recall': [],
            'F1 Score': []
        }

        segmented_metrics = {
            'Accuracy': [],
            'Precision': [],
            'Recall': [],
            'F1 Score': []
        }
        
        # The predicted data of each model is also aggregated by the most frequent label
        # and metrics are calculated for both aggregated and segmented data
        for model_name, model_info in self.data['models'].items():
            y_pred = model_info['y_pred']

            pred_df = pd.DataFrame({
                'id': test_id,
                'label': y_pred,
                'dataset_id': dataset_id
            })

            
            pred_df = pred_df.groupby('id').agg(lambda x: x.mode()[0])
            

            self.data["models"][model_name]['pred_df'] = pred_df
            
            # aggregated metrics
            accuracy = accuracy_score(actual_df['label'], pred_df['label'])
            precision = precision_score(actual_df['label'], pred_df['label'], average=scores_average)
            recall = recall_score(actual_df['label'], pred_df['label'], average=scores_average)
            f1 = f1_score(actual_df['label'], pred_df['label'], average=scores_average)

            # segmented metrics
            accuracy_s = accuracy_score(y_test, y_pred)
            precision_s = precision_score(y_test, y_pred, average=scores_average)
            recall_s = recall_score(y_test, y_pred, average=scores_average)
            f1_s = f1_score(y_test, y_pred, average=scores_average)
            
            metrics['Accuracy'].append(accuracy)
            metrics['Precision'].append(precision)
            metrics['Recall'].append(recall)
            metrics['F1 Score'].append(f1)

            segmented_metrics['Accuracy'].append(accuracy_s)
            segmented_metrics['Precision'].append(precision_s)
            segmented_metrics['Recall'].append(recall_s)
            segmented_metrics['F1 Score'].append(f1_s)

            model_names.append(model_name)
            self.data['models'][model_name]['metrics'] = {'Accuracy': (accuracy_s, accuracy), 'Precision': (precision_s, precision), \
                                                          'Recall': (recall_s, recall), 'F1 Score': (f1_s, f1)}
        metrics_list = [metrics, segmented_metrics]

        return metrics_list, model_names
    

    def print_accuracy(self, both=True):
        """
        Print the accuracy of each model on the test dataset. (aggregated and segmented data)
        Data is aggregated by choosing the most frequent label per column id.

        Args:
            both (bool, optional): Whether to print the accuracy of both aggregated and segmented data or only print the accuracy of \
                                   the aggregated data. Defaults to True.
        """

        if both:
            data_length_segmented = len(self.data['test_data']['y'])
            data_length = len(self.data['actual_df']['label'])
            metrics_segmented = self.metrics[1]
            metrics = self.metrics[0]
            for i, model_name in enumerate(self.model_names):
                accuracy = metrics['Accuracy'][i]
                accuracy_s = metrics_segmented['Accuracy'][i]
                print(f'{model_name} Test Accuracy: {accuracy_s}, length: {data_length_segmented}')
                print(f'{model_name} Most frequent label Test Accuracy: {accuracy}, length: {data_length}')
        else:   # Print metrics of aggregated data only for each model
            data_length = len(self.data['actual_df']['label'])
            for i, model_name in enumerate(self.model_names):
                accuracy = self.metrics[0]['Accuracy'][i]
                print(f'{model_name} Test Accuracy: {accuracy}, length: {data_length}')

    def save_classification_report(self, save_path=None):
        """Save the classification report for each model as csv files.
        
        Args:
            save_path (str, optional): The file path to save the classification reports. Defaults to None.
        """
        for model_name, model_info in self.data['models'].items():
            pred_df = model_info['pred_df']
            actual_df = self.data["actual_df"]
            pred_label = self.data['label_encoder'].inverse_transform(pred_df['label'])
            actual_label = self.data['label_encoder'].inverse_transform(actual_df['label'])
            
            report = classification_report(actual_label, pred_label, output_dict=True)
            report_df = pd.DataFrame(report).transpose()

            if save_path:
                os.makedirs(save_path, exist_ok=True)
                report_df.to_csv(f"{save_path}/classification_report_{model_name}.csv")
                print(f"Classification report saved to {save_path}/classification_report_{model_name}.csv")
            else:
                print(f"Classification report for {model_name}:")
                print(report_df)
    

    def plot_metrics(self, save_path=None):
        """Evaluate all models on the test dataset and plot their performance metrics as a bar plot.
        
        Args:
            save_path (str, optional): The file path to save the plot. If None, the plot will be displayed. Defaults to None.
        """
        n_groups = len(self.data['models'])
        fig, ax = plt.subplots()
        index = range(n_groups)
        bar_width = 0.2
        opacity = 0.8

        for i, (metric_name, scores) in enumerate(self.metrics[0].items()):
            plt.bar([p + bar_width*i for p in index], scores, bar_width, alpha=opacity, label=metric_name)

        # Determine the minimum score to set the y-axis lower limit
        min_score = min(min(scores) for metric in self.metrics for scores in metric.values())
        y_min = min(0.9, min_score - 0.1)

        plt.xlabel('Model')
        plt.ylabel('Scores')
        plt.title('Model Comparison')
        plt.xticks([p + bar_width for p in index], self.model_names, rotation=45)
        plt.legend()
        plt.ylim(y_min, 1)
        plt.tight_layout()

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            plt.savefig(f"{save_path}/metrics")
            print(f"Plot saved to {save_path}/metrics.png")
        else:
            plt.show()


    def plot_confusion_matrix(self, numbers=False, save_path=None):
        """
        Plot the confusion matrix for each model in the data.

        Args:
            numbers (bool, optional): Whether to display the numbers in the confusion matrix. Defaults to False.
            save_path (str, optional): The file path to save the plot. If None, the plot will be displayed. Defaults to None.
        """
        label_encoder = self.data['label_encoder']
        actual_df = self.data["actual_df"]
        actual_label = label_encoder.inverse_transform(actual_df['label'])
        for model_name, model_info in self.data['models'].items():
            pred_df = model_info['pred_df']
            pred_label = label_encoder.inverse_transform(pred_df['label'])
            confusion_matrix_values = confusion_matrix(actual_label, pred_label, labels=label_encoder.classes_)
            plt.figure(figsize=(12, 8))
            plt.imshow(confusion_matrix_values, interpolation='nearest', cmap='viridis')
            plt.title(f'{model_name} Confusion Matrix')
            plt.colorbar()
            tick_marks = np.arange(len(label_encoder.classes_))
            plt.gca().set_xticks(tick_marks - 0.5, minor=True)
            plt.gca().set_yticks(tick_marks - 0.5, minor=True)
            plt.grid(which='minor', color='gray', linestyle='-', linewidth=2)
            plt.gca().tick_params(which='minor', size=0)
            plt.xticks(tick_marks, label_encoder.classes_, rotation=45, ha='right')
            plt.yticks(tick_marks, label_encoder.classes_)
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.tight_layout(pad=2.0)

            if numbers:
                for i in range(confusion_matrix_values.shape[0]):
                    for j in range(confusion_matrix_values.shape[1]):
                        plt.text(j, i, format(confusion_matrix_values[i, j], 'd'),
                                ha="center", va="center", color="white" if confusion_matrix_values[i, j] > confusion_matrix_values.max() / 2. else "black")

            if save_path:
                os.makedirs(save_path, exist_ok=True)
                plt.savefig(f"{save_path}/Confusion_Matrix_{model_name}")
                print(f"Plot saved to {save_path}/Confusion_Matrix_{model_name}.png")
            else:
                plt.show()
    
    def plot_mismatch_count(self, save_path=None):
        """Plots the amount of mismatches per Dataset ID for each model.
        
        Args:
            save_path (str, optional): The file path to save the plot. If None, the plot will be displayed. Defaults to None.
        """
        actual_df = self.data["actual_df"]
        for model_name, model_info in self.data['models'].items():
            pred_df = model_info['pred_df']

            assert 'dataset_id' in actual_df.columns and 'dataset_id' in pred_df.columns, "dataset_id column is missing"
            mismatch_df = actual_df[actual_df['label'] != pred_df['label']]

            # Count mismatches per dataset_id
            mismatch_counts = mismatch_df.groupby('dataset_id').size()


            plt.figure(figsize=(10, 6))
            mismatch_counts.plot(kind='bar')
            plt.title(f'Mismatch Count per Dataset ID for {model_name}')
            plt.xlabel('Dataset ID')
            plt.ylabel('Mismatch Count')
            plt.xticks(rotation=45)
            plt.tight_layout()
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                plt.savefig(f"{save_path}/mismatches_{model_name}")
                print(f"Plot saved to {save_path}/mismatches_{model_name}.png")
            else:
                plt.show()
        
    
    def log_to_mlflow(self, experiment_name='Autology', run_name=None, graphs_path=None):
        """Logs model metrics, parameters, and artifacts to MLflow.

        Args:
            experiment_name (str, optional): Name of the MLflow experiment. Defaults to 'Autology'.
            run_name (str, optional): Name of the MLflow run. Defaults to None.#
            graphs_path (str, optional): The path to save the plots. If None, the plots will not be saved. Defaults to None.

        """
        os.makedirs("data/mlflow", exist_ok=True)

        full_path = os.path.abspath("data/mlflow")
        mlflow.set_tracking_uri(f"file:///{full_path}")
        mlflow.set_experiment(experiment_name)

        # Iterate over each model and log corresponding to model type (needs to be defined)
        # can easily be costumized if different data should be logged (look into mlflow documentation) 
        for model_name, model_info in self.data['models'].items():
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tag("model_name", model_name)
                model = model_info['model']
                metrics = model_info['metrics']

                # log metrics
                for metric_name, metric_scores in metrics.items():
                    for i, metric_score in enumerate(metric_scores):
                        mlflow.log_metric(f'{model_name}_{metric_name}', metric_score, step=i)
                
                # Get model parameters if model has get_params method
                if hasattr(model, 'get_params') and not isinstance(model, LSTModel):
                    default_model = type(model)()
                    default_params = default_model.get_params()
                    model_params = model.get_params()

                    # Function to serialize parameters for comparison/logging
                    def serialize_param(param):
                        try:
                            return json.dumps(param, sort_keys=True)
                        except TypeError:
                            return str(param)

                    # Only get non default parameters (otherwise every possible param will be logged)
                    given_params = {}
                    for param, value in model_params.items():
                        serialized_value = serialize_param(value)
                        default_value = default_params.get(param)
                        serialized_default_value = serialize_param(default_value)
                        # Check if the parameter is different from the default or not present in the default model
                        if serialized_value != serialized_default_value or param not in default_params:
                            given_params[param] = value

                    # Log parameters
                    for param_name, param_value in given_params.items():
                        mlflow.log_param(f'{model_name}_{param_name}', param_value)
                    
                    # Logs every param (even default ones)
                    #params = model.get_params()
                    # for param_name, param_value in given_params.items():
                    #     mlflow.log_param(f'{model_name}_{param_name}', param_value)

                test_data = self.data['test_data']['X']
                train_data = self.data['train_data']['X']
                y_pred = model_info['y_pred']
                train_data = self.data['train_data']['X']
                
                # Infer model signature
                signature = mlflow.models.infer_signature(np.array(test_data), np.array(y_pred))

                # Log Datasets
                train_dataset = mlflow.data.from_pandas(train_data)
                test_dataset = mlflow.data.from_pandas(test_data)
                mlflow.log_input(train_dataset, 'Train')
                mlflow.log_input(test_dataset, 'Test')
                

                # log models according to defined "wrapper" (if's below)
                # change if different data should be logged per model type or add new models types if needed
                if isinstance(model, XGBClassifier):
                    mlflow.xgboost.log_model(xgb_model=model, artifact_path=f'{model_name}', signature=signature)
                    importance = model.get_booster().get_score(importance_type='weight')

                    # plot and log feature importance
                    importance_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                    labels, values = zip(*importance_items)
                    fig, ax = plt.subplots(figsize=(10, 8))
                    ax.barh(labels, values, align='center', height=0.5) 
                    ax.set_yticks(labels)
                    ax.set_yticklabels(labels)
                    ax.invert_yaxis()
                    ax.set_xlabel('Importance')
                    ax.set_title('Feature Importance')
                    plt.tight_layout(pad=2.0)
                    

                    mlflow.log_figure(fig, 'feature_importance_custom.png')

                    if graphs_path:
                        os.makedirs(graphs_path, exist_ok=True)
                        plt.savefig(f"{graphs_path}/feature_importance_{model_name}.png", bbox_inches='tight')

                    with open('feature_importance.json', 'w') as f:
                        json.dump(importance, f)
                    mlflow.log_artifact('feature_importance.json')
                    os.remove('feature_importance.json')
                
                # Not in sklearn base if because of available feature importance plot
                elif isinstance(model, RandomForestClassifier):
                    mlflow.sklearn.log_model(model, f'{model_name}', signature=signature)
                    importance = model.feature_importances_
                    labels = test_data.columns
                    importance, labels = zip(*sorted(zip(importance, labels)))
                    fig, ax = plt.subplots(figsize=(10, 8))
                    ax.barh(labels, importance)
                    ax.set_xlabel('Importance')
                    ax.set_title('Feature Importance')
                    plt.tight_layout(pad=2.0)
                    mlflow.log_figure(fig, 'feature_importance.png')
                    if graphs_path:
                        os.makedirs(graphs_path, exist_ok=True)
                        plt.savefig(f"{graphs_path}/feature_importance_{model_name}.png", bbox_inches='tight')

                # ! experimental 
                elif isinstance(model, LSTModel):
                    mlflow.tensorflow.log_model(model.model, f'{model_name}', signature=signature)
                    for i, layer in enumerate(model.layers):
                        # Log layer type
                        mlflow.log_param(f"layer_{i}_type", layer.__class__.__name__)
                        
                        # Log layer configuration (e.g., units for Dense, LSTM; rate for Dropout)
                        if hasattr(layer, 'units'):
                            mlflow.log_param(f"layer_{i}_units", layer.units)
                        if hasattr(layer, 'rate'):  # For Dropout layers
                            mlflow.log_param(f"layer_{i}_dropout_rate", layer.rate)

                        # Log activation function, if applicable
                        if hasattr(layer, 'activation'):
                            activation = layer.activation
                            if callable(activation):
                                activation_name = activation.__name__ if hasattr(activation, '__name__') else str(activation)
                            else:
                                activation_name = activation
                            mlflow.log_param(f"layer_{i}_activation", activation_name)


                        # Log output shape
                        if hasattr(layer, 'output_shape'):
                            mlflow.log_param(f"layer_{i}_output_shape", layer.output_shape)

                    # Log fit parameters
                    for param, value in model.get_fit_params().items():
                        mlflow.log_param(f"fit_{param}", value)

                    # Log optimizer, loss, and metrics
                    mlflow.log_param("optimizer", str(model.optimizer.__class__.__name__))
                    mlflow.log_param("loss", model.loss if isinstance(model.loss, str) else model.loss.__name__)
                    if model.metrics:
                        mlflow.log_param("metrics", [metric.name if hasattr(metric, 'name') else metric.__name__ for metric in model.metrics])
                
                # base sklearn wrapper from mlflow
                elif isinstance(model, BaseEstimator):
                    mlflow.sklearn.log_model(model, f'{model_name}', signature=signature)
