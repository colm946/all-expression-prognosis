import pandas as pd
import numpy as np
from pathlib import Path
import copy

import sklearn
import sksurv
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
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

common_patients = clinical_df.index.intersection(expression_df.index)
clinical_df = clinical_df.loc[common_patients]
expression_df = expression_df.loc[common_patients]

raw_vital = (clinical_df["demographic.vital_status"]!="Alive").to_numpy(dtype=bool)

x = pd.concat([clinical_df[["demographic.age_at_index", "demographic.sex_at_birth"]], expression_df], axis=1)
y = Surv.from_arrays(event=raw_vital, time=clinical_df["demographic.time"])

x_train, x_test, y_train, y_test = train_test_split(x, y, shuffle=True, test_size=0.2, random_state=42, stratify=raw_vital)

k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
split = k_fold.split(x_train, y_train["event"])

clinical_columns = ["demographic.age_at_index", "demographic.sex_at_birth"]

all_lists = []
for i, (train_index, val_index) in enumerate(split):

    temp_estimator = make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=0.9, alpha_min_ratio=0.01, max_iter=100000))

    x_fold_train, x_fold_val = x_train.iloc[train_index], x_train.iloc[val_index]
    y_fold_train, y_fold_val = y_train[train_index], y_train[val_index]

    keep_mask = (x_fold_train[expression_df.columns.to_list()]>1).mean(axis=0)>=0.1
    expressed_genes = keep_mask[keep_mask].index.tolist()
    
    x_train_log = np.log2(x_fold_train[expressed_genes] + 1)
    passed_genes = x_train_log.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()

    selected_columns = clinical_columns + passed_genes

    x_fold_train_ready = pd.concat([x_fold_train[clinical_columns], np.log2(x_fold_train[passed_genes] + 1)], axis=1)
    x_fold_val_ready = pd.concat([x_fold_val[clinical_columns], np.log2(x_fold_val[passed_genes] + 1)], axis=1)


    temp_estimator.fit(x_fold_train_ready, y_fold_train)

    test_score = (temp_estimator.score(x_fold_val_ready, y_fold_val))

    coxnet = temp_estimator[-1]
    used = coxnet.coef_[:,-1] != 0
    names = x_fold_train_ready.columns[used]

    gene_names = [g for g in names if g not in clinical_columns]
    all_lists.append(set(gene_names))
    #print(f"Fold {i} | Kept {len(passed_genes)} genes -> {n_nonzero} non-zero | Val C-index: {test_score:.4f}")

from collections import Counter

counts = Counter()
for s in all_lists:
    for g in s:
        counts[g] += 1

for k in [5, 4, 3]:
    n = sum(1 for g, c in counts.items() if c >= k)
    print(f"Genes in >={k}/5 folds: {n}")