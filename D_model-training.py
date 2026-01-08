# %%
################## Training Pipeline ##################
%load_ext autoreload
%autoreload 2

import pandas as pd
from sklearn.pipeline import Pipeline
from utils.data.preprocessing import Debugger
from utils.training.models_and_training import ModelTrainer, DropFeatures, ModelEvaluator, CustomTrainTestSplit, \
                                LSTModel, ApplySmote, UnderSampler, DropData
from utils.visualization.plots import vis_plot_class_distribution

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from xgboost import XGBClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours as enn, RandomUnderSampler, \
                                    CondensedNearestNeighbour as cnn
from imblearn.combine import SMOTETomek, SMOTEENN


# load preprocessed data from file
file_name = "full_tsdaily_pycatch22"
processed_data = pd.read_csv(f"data/preprocessed_data/{file_name}.csv", index_col=0)



# %%
# Define Models:
#   add wanted models to models dictionary 
#   define a simple class wrapper in models_and_training.py for new models (look at existing models)
#   and add if new type to ModelEvaluator.log_to_mlflow()
#       for example if BaseEstimator, TransformerMixin is inherited in the class wrapper the manual mlflow logging function 
#       will handle this as a sklearn model (see models_and_training.py ModelEvaluator.log_to_mlflow())
random_state = 42
unique_classes_count = len(processed_data['class'].unique())

# Drop Data with too few samples
processed_data, unique_classes_count = DropData(processed_data, threshold = 200)

models = {
    'KNN': KNeighborsClassifier(n_neighbors=unique_classes_count),
    'RandomForest': RandomForestClassifier(random_state=random_state),
    # 'RandomForest_b': RandomForestClassifier(class_weight='balanced'),
    # 'RandomForest_bb': RandomForestClassifier(class_weight='balanced_subsample'),

    # 'RandomForest_imbl': BalancedRandomForestClassifier(),
    # 'RandomForest_imblearn_b': BalancedRandomForestClassifier(class_weight='balanced'),
    # 'RandomForest_imblearn_bb': BalancedRandomForestClassifier(class_weight='balanced_subsample'),

    'SVC': SVC(kernel = "linear", class_weight = "balanced", max_iter = 5000, random_state=random_state),

    'XGBoost': XGBClassifier(objective='multi:softmax', num_class=unique_classes_count, random_state=random_state),
    'LogisticRegression': LogisticRegression(penalty='l2', max_iter=5000, multi_class='ovr', random_state=random_state),
    # 'LSTM' : LSTModel(epochs=1, batch_size=32), # ! experimental

    'GaussianNB': GaussianNB(),
}



debugger_splitted = Debugger()
debugger_under = Debugger()
debugger_over = Debugger()
training_pipeline = Pipeline(steps=[
    # ('Drop Features', DropFeatures(drop_features=True, drop_raw_data=False)),

    # ! splits grouped by column id not dataset id
    ('TrainTestSplit', CustomTrainTestSplit(group_col='id', test_size=0.2, random_state=42)),
    ('DebuggerX', debugger_splitted),

    # I just read imbalanced-learn documentation and tried to implement some of the methods
    # my thought process was to first undersample highly redundant data and then undersample randomly if needed
    # and then if still imbalanced use SMOTE (or remove data)
    # as far as i understood it is far better to use weighted functions/probabilities for training models instead of over-/undersampling

    # ! Experimental (not fully implemented)
    # ('Under_redundant', UnderSampler(mode=cnn(sampling_strategy='majority', random_state=42, n_neighbors = None, n_seeds_S=1, n_jobs=None), custom_sampling_strategy='upper', threshold=2000)),
    
    # ('Under_controlled', UnderSampler(mode=RandomUnderSampler(sampling_strategy='majority', random_state=42), custom_sampling_strategy='upper', threshold=5000)), 
    # ('DebuggerUnder', debugger_under),

    # Function is only wrapper for imblearn SMOTE methods; not much changed
    # only oversample if needed; try to have balanced dataset with undersampling only or use weighted model training
    # ('over_Smote', ApplySmote(mode=SMOTEENN(sampling_strategy='auto', random_state=42, enn=enn(sampling_strategy='auto', n_neighbors=5)))),

    # ('over_Smote', ApplySmote(mode=SMOTE(sampling_strategy='auto', random_state=42))),

    # ('over_Smote', ApplySmote(mode=SMOTETomek(sampling_strategy='auto', random_state=42)))
    # ('DebuggerOver', debugger_over),

    # if using cross_val no fitted/trained models are saved (could easily be added but it was only used to quickly show cv results if needed)
    ('ModelTrainer', ModelTrainer(models, cross_val=False)), # train all models and save y_pred
], verbose=True)

output = training_pipeline.fit_transform(processed_data)

# %%
# for analyzing under-/oversampled data
vis_plot_class_distribution(debugger_splitted.X, plot_type = 'bar')

# %%
vis_plot_class_distribution(debugger_under.X, plot_type = 'bar')
vis_plot_class_distribution(debugger_over.X, plot_type = 'bar')

# %%
evaluator = ModelEvaluator(output, scores_average='macro') 

# Example what the data looks like after initialisation of ModelEvaluator:
# self.data = {'train_data': {'X': X, 'y': y, 'ids': ids, 'dataset_ids': dataset_ids},
#              'test_data': {'X': X, 'y': y, 'ids': ids, 'dataset_ids': dataset_ids},
#              'label_encoder': label_encoder,
#              'actual_df': actual_df,
#              'models': {model_name: {model: model_object, y_pred: y_pred, 'pred_df': pred_df,
#                                      metrics: {'Accuracy': (accuracy_s, accuracy), 'Precision': (precision_s, precision), \
#                                                'Recall': (recall_s, recall), 'F1 Score': (f1_s, f1)}}}
#     }
# %%
graphs_save_path = f"../Results/{file_name}"
evaluator.plot_metrics(f"{graphs_save_path}")
# evaluator.plot_metrics(None)
evaluator.print_accuracy()

# %%
evaluator.plot_confusion_matrix(numbers = True, save_path = f"{graphs_save_path}")

# %%
# Plots amount of mismatched per Dataset
evaluator.plot_mismatch_count(f"{graphs_save_path}")

# %%
# Saves classification report to csv
evaluator.save_classification_report(f"{graphs_save_path}")

# %%
# copy to terminal(check path) and open 127.0.0.1:5000 or localhost:5000 in browser
# mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri data/mlflow
# run this to log every model stored in output 
evaluator.log_to_mlflow(experiment_name='Autology', run_name=file_name, graphs_path=f"{graphs_save_path}")

# %%
