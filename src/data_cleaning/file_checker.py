import pandas as pd
import numpy as numpy

"""Strategy - restrict to primary diagnosis types."""

sample_sheet_path = "/workspaces/all-expression-prognosis/data/gdc_sample_sheet.tsv"
large_parquet = "/workspaces/all-expression-prognosis/data/processed/tpm_expression_matrix.parquet"
parquet_df = pd.read_parquet(large_parquet)
df = pd.read_csv(sample_sheet_path, sep="\t", comment="#")

def check_files():
    for file_id in df["File ID"]:
        try:
            sample_sheet_path.find(file_id)
        except:
            return f"File not found - id: {file_id}"

def count_patients():
    return df["Case ID"].nunique()


def count_primary_recurrence():
    primary = 0
    recurrence = 0
    other = 0

    for type in df["Tumor Descriptor"]:
        if type == "Primary":
            primary += 1
        elif type == "Recurrence":
            recurrence += 1
        else:
            other += 1

    return f"P: {primary}, R: {recurrence}, O: {other}"


def count_inf_nan():
    nan_count = df.isna().to_numpy().sum()
    inf_count = numpy.isinf(df.to_numpy()).sum()

    print(f"Total NaNs: {nan_count}")
    print(f"Total Inf values: {inf_count}")

print(parquet_df.shape[0])