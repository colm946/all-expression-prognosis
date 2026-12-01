"""Filtering out the repeated case ids, prioritizing earlier vials for accuracy."""

import pandas as pd
from pathlib import Path

clinical_data_folder = Path("/workspaces/all-expression-prognosis/data/clinical")
clinical_df = pd.read_csv(clinical_data_folder / "clinical.tsv", sep="\t", comment="#", na_values=["'--"])

parquet_df = pd.read_parquet("/workspaces/all-expression-prognosis/data/processed/tpm_expression_matrix.parquet")
case_ids = set(parquet_df.index.astype(str))
clinical_col = "cases.submitter_id"

filtered_clinical_df = clinical_df[clinical_df[clinical_col].isin(case_ids)].copy()
filtered_clinical_df = filtered_clinical_df.drop_duplicates(subset=[clinical_col], keep="first")
"""Opening up the clinical data and ensuring everything matches with the parquet file."""

filtered_clinical_df = filtered_clinical_df.dropna(subset=["diagnoses.days_to_last_follow_up"])
parquet_df = parquet_df.loc[filtered_clinical_df[clinical_col]]
filtered_clinical_df = (filtered_clinical_df.set_index(clinical_col).loc[parquet_df.index].reset_index())
#print(filtered_clinical_df[["demographic.vital_status", "demographic.days_to_death", "diagnoses.days_to_last_follow_up"]].shape)

output_path = Path("/workspaces/all-expression-prognosis/data/processed/filtered_clinical.tsv")
filtered_clinical_df.to_csv(output_path, sep="\t", index=False)

expression_output_path = Path("/workspaces/all-expression-prognosis/data/processed/filtered_tpm_expression_matrix.parquet")
parquet_df.to_parquet(expression_output_path)


"""Code to check percentage of missing values -> nan_count = filtered_clinical_df["diagnoses.progression_or_recurrence"].isna().to_numpy().sum()
print((452-nan_count)/452*100)"""