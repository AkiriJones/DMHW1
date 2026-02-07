import random

import pandas as pd

class DecisionNode:
    def __init__(self,attribute=None,prediction=None,children=None):
        self.attribute = attribute      # Feature that was split
        self.prediction = prediction    # What to predict if leaf
        self.children = children or {}            # Child node list



def binarization(plug):
    credit_risk_nominal = ['person_home_ownership', 'loan_intent', 'loan_grade']
    for nominal_val in credit_risk_nominal:
        unique_values = plug[nominal_val].unique()  # Get nominal unique values
        for value in unique_values:
            col_name = nominal_val + "_" + value
            plug[col_name] = (plug[nominal_val] == value).astype(int)
        plug.drop(columns=[nominal_val], inplace=True) # Drops the col now that the binarized one is in df
    if 'cb_person_default_on_file' in plug.columns: # Handles "Y" and "N" attribute
        plug['cb_person_default_on_file'] = plug['cb_person_default_on_file'].map({'Y': 1, 'N': 0})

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
        plug.drop(columns=[cont_val], inplace=True)
        # print(plug[[cont_val,col_name]].head())


def build_tree(plug):
    if len(plug['loan_status'].unique()) == 1:
        return DecisionNode(prediction=plug['loan_status'].iloc[0])
    if len(plug) < 5: # Return majority if fragmentation occurs
        majority_class = plug['loan_status'].mode()[0]
        return DecisionNode(prediction=majority_class)
    best_attr = find_best_split(plug)
    # print(best_attr)

    if best_attr is None:
        return DecisionNode(prediction=plug['loan_status'].mode()[0])

    curr_node = DecisionNode(attribute=best_attr)
    unique_values = plug[best_attr].unique()
    for val in unique_values:
        if not pd.isna(val):
            subset = plug[plug[best_attr] == val]
            if not len(subset) == 0:
                curr_node.children[val] = build_tree(subset)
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

def get_gain(plug,attr,target='loan_status'):
    valid_data = plug[plug[attr].notna()] #Drop NaN values
    if len(valid_data) == 0:
        return 0.0

    parent_gini = get_gini(valid_data[target])

    total_rows = len(valid_data) # total child gini
    weighted_child_gini = 0

    groups = valid_data.groupby(attr) # Group by attr values
    for value, group in groups:
        child_gini = get_gini(group[target]) # get child_node's gini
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


def print_tree(tree, stage = 0):
    indent = "   " * stage
    if tree.prediction is not None:
        print(f"{indent}PREDICT: {tree.prediction}")
        return

    print(f"{indent}[{tree.attribute} ?]")

    for value, child_node in tree.children.items():
        print(f"{indent}  --> If {value}:")
        print_tree(child_node, stage + 1)

def predict(node,data):
    #If we're at a leaf node, return prediction
    if node.prediction is not None:
        return node.prediction
    # get val for
    val = data[node.attribute]

    if val in node.children:
        return predict(node.children[val],data)
    else:
        return 0

def random_model_evaluation(plug):
    #Get class probability
    total_default = plug['loan_status'].sum()
    total = len(plug)
    p_of_default = total_default / total

    TP, FP, FN, TN = 0, 0, 0, 0
    print(f"\n --- Random Model Evaluation (Weighted p= {p_of_default:.2f}) ---")

    for index,row in plug.iterrows():
        actual = row['loan_status']
        prediction = 1 if random.random() < p_of_default else 0
        if prediction == 1 and actual == 1:
            TP += 1
        elif prediction == 0 and actual == 0:
            TN += 1
        elif prediction == 1 and actual == 0:
            FP += 1
        elif prediction == 0 and actual == 1:
            FN += 1
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2 * (precision * recall) / (precision + recall)
    print("\n--- Model Performance ---")
    print(f"Confusion Matrix: [TP: {TP}, FP: {FP}, TN: {TN}, FN: {FN}]")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

def evaluate_performance(tree,plug):
    TP = 0
    TN = 0
    FP = 0
    FN = 0

    for index, row in plug.iterrows():
        actual = row['loan_status']
        prediction = predict(tree,row)

        if prediction == 1 and actual == 1:
            TP += 1
        elif prediction == 0 and actual == 0:
            TN += 1
        elif prediction == 1 and actual == 0:
            FP += 1
        elif prediction == 0 and actual == 1:
            FN += 1
    precision = TP/(TP + FP)
    recall = TP/(TP + FN)
    f1 = 2*(precision*recall)/(precision+recall)
    print("\n--- Model Performance ---")
    print(f"Confusion Matrix: [TP: {TP}, FP: {FP}, TN: {TN}, FN: {FN}]")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return precision, recall, f1


def main():
    plug = pd.read_csv("credit_risk_dataset.csv") # Read in the dataset
    binarization(plug)
    discretization(plug)
    tree = build_tree(plug)
    evaluate_performance(tree,plug)
    random_model_evaluation(plug)
    # print_tree(tree)
    # print(plug.head())

if __name__ == "__main__":
    main()