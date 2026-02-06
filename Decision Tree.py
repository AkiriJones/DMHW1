import pandas as pd
import numpy as np
import sys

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
        print(plug[[cont_val,col_name]].head())



def main():
    plug = pd.read_csv("credit_risk_dataset.csv") # Read in the dataset
    # binarization(plug)
    discretization(plug)
    # print(plug.head())

if __name__ == "__main__":
    main()