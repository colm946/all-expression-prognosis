import pandas as pd
import numpy as np
from pathlib import Path
import copy

import sklearn
import sksurv
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

expression_df = pd.read_parquet("/workspaces/all-expression-prognosis/data/processed/filtered_tpm_expression_matrix.parquet")
clinical_df = pd.read_csv("/workspaces/all-expression-prognosis/data/processed/filtered_clinical.tsv", sep="\t", comment="#", usecols=["demographic.vital_status", "demographic.sex_at_birth", "demographic.age_at_index", "diagnoses.days_to_last_follow_up", "demographic.days_to_death", "cases.submitter_id"])
clinical_df = clinical_df.set_index("cases.submitter_id")

clinical_df["demographic.age_at_index"] = pd.to_numeric(clinical_df["demographic.age_at_index"], errors="coerce")

clinical_df["demographic.sex_at_birth"] = np.where(clinical_df["demographic.sex_at_birth"]=="female",0,1)

clinical_df = clinical_df.dropna(subset=["demographic.vital_status", "demographic.age_at_index", "demographic.sex_at_birth"])
raw_time = np.where(clinical_df["demographic.vital_status"]=="Alive", clinical_df["diagnoses.days_to_last_follow_up"], clinical_df["demographic.days_to_death"])
clinical_df["demographic.time"] = pd.to_numeric(raw_time, errors="coerce")
clinical_df = clinical_df.dropna(subset=["demographic.time"])

raw_vital = (clinical_df["demographic.vital_status"]!="Alive").to_numpy(dtype=bool)

x = clinical_df[["demographic.age_at_index", "demographic.sex_at_birth"]]
y = Surv.from_arrays(event=raw_vital, time=clinical_df["demographic.time"])

x_train, x_test, y_train, y_test = train_test_split(x, y, shuffle=True, test_size=0.2, random_state=42, stratify=raw_vital)

k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
split = k_fold.split(x_train, y_train["event"])

estimator = make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis())

for i, (train_index, test_index) in enumerate(split):
    temp_estimator = copy.deepcopy(estimator)

    temp_estimator.fit(x_train.iloc[train_index], y_train[train_index])
    training_score = (temp_estimator.score(x_train, y_train))


