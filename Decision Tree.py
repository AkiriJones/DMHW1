import pandas as pd
import numpy as np
import sys

class DecisionNode:
    def __init__(self,attribute=None,prediction=None,left=None,right=None):
        self.attribute = attribute      # Feature that was split
        self.prediction = prediction    # What to predict if leaf
        self.left = left                # Child node for No
        self.right = right              # Child node for Yes



def binarization(plug):
    credit_risk_nominal = ['person_home_ownership', 'loan_intent', 'loan_grade']
    for nominal_val in credit_risk_nominal:
        unique_values = plug[nominal_val].unique()  # Get nominal unique values
        for value in unique_values:
            col_name = nominal_val + "_" + value
            plug[col_name] = (plug[nominal_val] == value).astype(int)
        plug.drop(columns=[nominal_val])

def discretization(plug):
    credit_risk_continous = ['person_age','person_income','person_emp_length'
        ,'loan_amnt','loan_int_rate','loan_percent_income','cb_person_cred_hist_length']
    for cont_val in credit_risk_continous:
        col_name = cont_val + "_bin"
        valid_data = plug[cont_val].dropna()
        size = len(valid_data)
        sorted_data = valid_data.sort_values()
        bin_size = size / 4.0
        discrete_col = pd.Series(index=plug.index, dtype = 'float64')
        for i in range(size):
            bin_label = int(i//bin_size)
            if bin_label >= 4:
                bin_label = 3
            original_idx = sorted_data.index[i]
            discrete_col[original_idx] = bin_label
        plug[col_name] = discrete_col
        # print(plug[[cont_val,col_name]].head())


def build_tree(plug):
    if len(plug['loan_status'].unique()) == 1:
        return DecisionNode(prediction=plug['loan_status'].iloc[0])
    if len(plug) < 5:
        majority_class = plug['loan_status'].mode()[0]
        return DecisionNode(prediction=majority_class)
    best_attr = find_best_split(plug)
    print(best_attr)

    curr_node = DecisionNode(attribute=best_attr)

    if best_attr is None:
        return DecisionNode(prediction=plug['loan_status'].mode()[0])

    curr_node.right = build_tree(plug[plug[best_attr]] == 0)
    curr_node.left = build_tree(plug[plug[best_attr] == 1])

    return curr_node

def find_best_split(plug):
    best_gain = -1
    best_attr = None

    attributes = [col for col in plug.columns if col != 'loan_status']
    # For every column/attribute, get gain and determine best gain
    for attr in attributes:
        attr_data = plug[attr] # Get rows
        if not (len(attr_data.unique()) <= 1): # If there is more than unique val, split
            gain = get_gain(plug,attr)
            if gain > best_gain:
                best_gain = gain
                best_attr = attr
    return best_attr

def get_gain(plug,attr):
    valid_data = plug[attr].dropna() #Drop NaN values
    if len(valid_data) == 0:
        return 0.0

    parent_gini = get_gini(valid_data['loan_status'])

    total_rows = len(valid_data) # total child gini
    weighted_child_gini = 0

    groups = valid_data.groupby('loan_status') # Group by attr values
    for group in groups:
        child_gini = get_gini(group['loan_status']) # get child_node's gini
        weight = len(group)/total_rows # child_size / total_size
        weighted_child_gini += weight * child_gini

    return parent_gini - weighted_child_gini # gain

def get_gini(target):
    total = len(target)
    if total == 0:
        return 0.0
    # Count 0s and 1s (For 'loan_status')
    counts = target.value_counts()

    # Get sum of probabilities^2
    sum_probs = 0
    for count in counts:
        prob = count/total
        sum_probs += prob**2

    return 1 - sum_probs

def main():
    plug = pd.read_csv("credit_risk_dataset.csv") # Read in the dataset
    binarization(plug)
    discretization(plug)
    build_tree(plug)
    # print(plug.head())

if __name__ == "__main__":
    main()