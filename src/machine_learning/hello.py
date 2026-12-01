import pandas as pd
import numpy as np
from pathlib import Path

import sklearn
import sksurv
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sksurv.util import Surv

# true for death, false for alive at final data point - using demographic.days_to_death
# 1 for men, 0 for women
# scale age between years and days

expression_df = pd.read_parquet("/workspaces/all-expression-prognosis/data/processed/filtered_tpm_expression_matrix.parquet")
clinical_df = pd.read_csv("/workspaces/all-expression-prognosis/data/processed/filtered_clinical.tsv", sep="\t", comment="#", usecols=["demographic.vital_status", "demographic.sex_at_birth", "demographic.age_at_index", "diagnoses.days_to_last_follow_up", "demographic.days_to_death", "cases.submitter_id"])
clinical_df = clinical_df.set_index("cases.submitter_id")

raw_time = np.where(clinical_df["demographic.vital_status"]=="Alive", clinical_df["diagnoses.days_to_last_follow_up"], clinical_df["demographic.days_to_death"])
clinical_df["demographic.time"] = pd.to_numeric(raw_time, errors="coerce")

clinical_df["demographic.age_at_index"] = pd.to_numeric(clinical_df["demographic.age_at_index"], errors="coerce")

raw_vital = (clinical_df["demographic.vital_status"]!="Alive").to_numpy(dtype=bool)
clinical_df["demographic.sex_at_birth"] = np.where(clinical_df["demographic.sex_at_birth"]=="female",0,1)

#print(clinical_df[["diagnoses.days_to_last_follow_up", "demographic.vital_status", "demographic.age_at_index"]].head(50))

#print(clinical_df.head(10).drop(columns=["demographic.days_to_death", "diagnoses.days_to_last_follow_up"]))

# 80% train and 20% test split, stratify by vital_status, use random seed to keep fixed

x = clinical_df[["demographic.age_at_index", "demographic.sex_at_birth"]]
y = Surv.from_arrays(event=raw_vital, time=pd.to_numeric(raw_time))

x_train, x_test, y_train, y_test = train_test_split(x, y, shuffle=True, test_size=0.2, random_state=42, stratify=raw_vital)

k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
split = k_fold.split(x_train, y_train["event"])


"""

Code that saved the training data. 

x_train_path = Path("/workspaces/all-expression-prognosis/data/processed/x_train_data.tsv")
x_test_path = Path("/workspaces/all-expression-prognosis/data/processed/x_test_data.tsv")

x_train.to_csv(x_train_path, sep="\t", index=True)
x_test.to_csv(x_test_path, sep="\t", index=True)"""