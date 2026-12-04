"""

Code that saved the training data. 

x_train_path = Path("/workspaces/all-expression-prognosis/data/processed/x_train_data.tsv")
x_test_path = Path("/workspaces/all-expression-prognosis/data/processed/x_test_data.tsv")

x_train.to_csv(x_train_path, sep="\t", index=True)
x_test.to_csv(x_test_path, sep="\t", index=True)"""

# true for death, false for alive at final data point - using demographic.days_to_death
# 1 for men, 0 for women
# scale age between years and days

# 80% train and 20% test split, stratify by vital_status, use random seed to keep fixed