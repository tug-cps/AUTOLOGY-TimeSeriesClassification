import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# After Preprocessing
def vis_plot_class_distribution(data, plot_type = 'bar', choose_split = 'train'):
    '''Plots the class distribution of the data.

    Args:
        data (dict or list): The data to plot. If a dictionary, it should have the following keys:
            'train_data' (dict): The training data.
            'test_data' (dict): The testing data.
            'label_encoder' (LabelEncoder): The label encoder.
        plot_type (str, optional): The type of plot to generate. Either 'bar' or 'pie'. Defaults to 'bar'.
        choose_split (str, optional): The split to use for plotting. Either 'train' or 'test'. Defaults to 'train'.
    '''
    class_counts = {}
    
    if isinstance(data, dict):
        if choose_split == 'train':
            choose_split = 'train_data'
        elif choose_split == 'test':
            choose_split = 'test_data'
        unique_numbers, counts = np.unique(data[choose_split]['y'], return_counts=True)
        unique_classes = data['label_encoder'].inverse_transform(unique_numbers)
        class_counts = dict(zip(unique_classes, counts))
    elif isinstance(data, list):
        for col_data in data:
            if col_data.get('col_data') is None:
                print("Invalid data. Please provide a dictionary with 'col_data' key.")
                return
            col_class = col_data['col_class']
            col_segments_count = len(col_data['col_data'])
            if col_class in class_counts:
                class_counts[col_class] += col_segments_count
            else:
                class_counts[col_class] = col_segments_count
    else:
        print("Invalid data type. Please provide a dictionary or a list of dictionaries.")
        return
    
    sorted_classes = sorted(class_counts, key=class_counts.get, reverse=True)
    sorted_counts = [class_counts[c] for c in sorted_classes]
    
    if plot_type == 'pie':
        threshold = 0.025  # Adjust as needed
        total_count = sum(sorted_counts)
        labels = []
        sizes = []
        explode = []
        other_count = 0
        
        for cls, count in zip(sorted_classes, sorted_counts):
            percentage = count / total_count
            if percentage < threshold:
                other_count += count
            else:
                labels.append(cls)
                sizes.append(count)
                explode.append(0.1 if percentage < 0.2 else 0)
        
        if other_count > 0:
            labels.append('Others')
            sizes.append(other_count)
            explode.append(0.1)
        
        plt.figure(figsize=(8, 8))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, explode=explode)
        plt.title('Class Distribution')
        plt.axis('equal')
        plt.show()
    
    elif plot_type == 'bar':
        plt.figure(figsize=(10, 6))
        bars = sns.barplot(x=sorted_classes, y=sorted_counts)
        plt.xlabel('Class')
        plt.ylabel('Segment Count')
        plt.title('Class Distribution')
        plt.xticks(rotation=45)
        
        # Annotate bars with their y-values if they are relatively smaller
        max_height = max(sorted_counts)
        threshold = 0.1  # Set a threshold (10% of the max height)
        for bar in bars.patches:
            bar_height = bar.get_height()
            if bar_height < max_height * threshold:
                plt.text(bar.get_x() + bar.get_width() / 2, bar_height, f'{int(bar_height)}', 
                         ha='center', va='bottom')
        
        plt.show()


# Before Preprocessing
def plot_class_distribution(statistics, title):
    class_distributions = {dataset_id: stats['class_distribution'] for dataset_id, stats in statistics.items()}
    combined_class_distribution = pd.DataFrame(class_distributions).fillna(0).sum(axis=1).sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=combined_class_distribution.values, y=combined_class_distribution.index, hue=combined_class_distribution, palette='viridis')
    plt.title(f'Class Distribution: {title}')
    plt.legend([],[], frameon=False)
    plt.xlabel('Hours of data')
    plt.ylabel('Class')
    plt.show()

def plot_unit_distribution(statistics, title):
    unit_distributions = {dataset_id: stats['unit_distribution'] for dataset_id, stats in statistics.items()}
    combined_unit_distribution = pd.DataFrame(unit_distributions).fillna(0).sum(axis=1).sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=combined_unit_distribution.values, y=combined_unit_distribution.index, hue=combined_unit_distribution,palette='viridis')
    plt.title(f'Unit Distribution: {title}')
    plt.legend([],[], frameon=False)
    plt.xlabel('Hours of data')
    plt.ylabel('Unit')
    plt.show()


