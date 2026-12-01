"""
What this script does
- Loads 3 public datasets
- Cleans and standardizes them
- Saves cleaned outputs to /processed
- Stores cleaned tables in SQLite (/processed/cosc301_liver_project.db)
- Runs the parts of the pipeline handled in Python / SQL support
- Saves plots to /processed/plots
- Writes a short text summary to /processed/analysis_summary.txt

Note:
- The RStudio file handles the liver cancer exploratory/statistical section:
  * distribution of liver cancer cases
  * liver cancer proportion by hepatitis B status
  * hepatitis B cancer probability summary
  * chi-square test
- Those outputs are intentionally removed here.
- Logistic regression for liver cancer prediction is kept here.
"""

from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd

# 0. PATHS
# Get name of folder holding this script. 
DATA_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = DATA_DIR / "processed" # Post pipeline folder
PLOTS_DIR = PROCESSED_DIR / "plots" # Folder for plots in the post pipeline folder

# Make the directories if they don't exist
PROCESSED_DIR.mkdir(exist_ok=True) 
PLOTS_DIR.mkdir(exist_ok=True)

DB_PATH = PROCESSED_DIR / "cosc301_liver_project.db" # Path for SQLite database in the post pipeline folder
SUMMARY_PATH = PROCESSED_DIR / "analysis_summary.txt" # Path for post pipeline summary

# Helper functions
def save_current_plot(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()

def write_summary(lines: list[str]) -> None:
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


# 1. LOAD DATA
hepData = pd.read_csv("HepatitisCdata.csv")
deaData = pd.read_csv("cause_of_deaths.csv")
cancerData = pd.read_csv("synthetic_liver_cancer_dataset.csv")

# 2. CLEAN/PROCESS DATA
# Hepatitis C dataset
hepData = hepData.drop(columns=["Unnamed: 0"])
hepData["Category"] = hepData["Category"].str.split("=").str[1]
hepData = hepData.dropna()
hepData = hepData[hepData["Category"] != "suspect Blood Donor"]

# Cause of deaths dataset
deaData.columns = deaData.columns.str.lower().str.strip().str.replace(" ", "_")

# Liver cancer dataset
cancerData.columns = cancerData.columns.str.lower().str.strip().str.replace(" ", "_")
cancerData = cancerData.dropna()
# Extracting desireable data
for col in ["gender", "alcohol_consumption", "smoking_status", "physical_activity_level"]:
    if col in cancerData.columns:
        cancerData[col] = cancerData[col].str.strip()

# 3. SAVE CLEANED FILES IN CSV AND SQLITE
hepData.to_csv(PROCESSED_DIR / "hepatitisC_cleaned.csv", index=False)
deaData.to_csv(PROCESSED_DIR / "cause_of_deaths_cleaned.csv", index=False)
cancerData.to_csv(PROCESSED_DIR / "liver_cancer_cleaned.csv", index=False)

with sqlite3.connect(DB_PATH) as conn:
    hepData.to_sql("hepatitis_c_cleaned", conn, if_exists="replace", index=False)
    deaData.to_sql("cause_of_deaths_cleaned", conn, if_exists="replace", index=False)
    cancerData.to_sql("liver_cancer_cleaned", conn, if_exists="replace", index=False)

# 4. ANALYSIS
summary_lines: list[str] = []

# HEPATITIS C ANALYSIS
print("\n=== Hepatitis C Dataset Analysis ===")
summary_lines.append("=== Hepatitis C Dataset Analysis ===")

# Print biomarker averages by category
hep_grouped = hepData.groupby("Category").mean(numeric_only=True)
print("\nAverage biomarker values by category:")
print(hep_grouped)
summary_lines.append("Average biomarker values by category:")
summary_lines.append(hep_grouped.to_string())
summary_lines.append("")

# Predict whether someone has cirrhosis, fibrosis/hepatitis, or is a blood donor based on biomarker thresholds
def predictCategory(row: pd.Series) -> str:
    if row["BIL"] > 30 and row["ALB"] < 35 and row["CHE"] < 5:
        return "Cirrhosis"
    elif row["AST"] > 55 and row["GGT"] > 40:
        return "Fibrosis/Hepatitis" # Grouping fibrosis and hepatitis together due to similar biomarker profiles
    else:
        return "Blood Donor"

# New columns for predicted category and simplified actual category
def simplifyActual(cat: str) -> str:
    if cat == "Cirrhosis":
        return "Cirrhosis"
    if cat in ["Fibrosis", "Hepatitis"]:
        return "Fibrosis/Hepatitis"
    else:
        return "Blood Donor"

# Apply the functions to create new columns
hepData["Predicted"] = hepData.apply(predictCategory, axis=1)
hepData["ActualSimplified"] = hepData["Category"].apply(simplifyActual)
# Calculate accuracy of the rule-based classification
hep_correct = (hepData["Predicted"] == hepData["ActualSimplified"]).sum()
hep_total = len(hepData)
hep_accuracy = hep_correct / hep_total

print(f"\nRule-based classification correct: {hep_correct}")
print(f"Total observations: {hep_total}")
print(f"Accuracy: {hep_accuracy:.2%}")
summary_lines.extend(
    [
        f"Rule-based classification correct: {hep_correct}",
        f"Total observations: {hep_total}",
        f"Accuracy: {hep_accuracy:.2%}",
        "",
    ]
)

# GLOBAL MORTALITY ANALYSIS
print("\n=== Cause of Death Dataset Analysis ===")
summary_lines.append("=== Cause of Death Dataset Analysis ===")

global_deaths = deaData[["acute_hepatitis", "alcohol_use_disorders"]].sum()
print("\nGlobal total deaths:")
print(global_deaths)
summary_lines.append("Global total deaths:")
summary_lines.append(global_deaths.to_string())
summary_lines.append("")

ax = global_deaths.plot(kind="bar", title="Global Deaths: Acute Hepatitis vs Alcohol Use Disorders")
ax.set_ylabel("Number of Deaths")
ax.ticklabel_format(style="plain", axis="y")
plt.xticks(rotation=0)
save_current_plot("global_deaths_bar.png")

hep_trends = deaData.groupby("year")[["acute_hepatitis", "alcohol_use_disorders"]].sum()
ax = hep_trends.plot(title="Acute Hepatitis vs Alcohol Use Disorder Deaths Over Time")
ax.set_ylabel("Deaths")
save_current_plot("global_deaths_trend.png")

countries = ["Pakistan", "Bangladesh", "Ethiopia", "Indonesia", "Nigeria"]
plt.figure()
for country in countries:
    subset = deaData[deaData["country/territory"] == country]
    yearly = subset.groupby("year")["acute_hepatitis"].sum()
    plt.plot(yearly.index, yearly.values, label=country)
plt.title("Acute Hepatitis Deaths Over Time by Country")
plt.xlabel("Year")
plt.ylabel("Deaths")
plt.legend()
save_current_plot("country_hepatitis_trends.png")

countryTrends = deaData.groupby(["country/territory", "year"])["acute_hepatitis"].sum().unstack()
change = countryTrends.iloc[:, -1] - countryTrends.iloc[:, 0]
print("\nTop increases in acute hepatitis deaths:")
print(change.sort_values(ascending=False).head(5))
print("\nTop decreases in acute hepatitis deaths:")
print(change.sort_values().head(5))
summary_lines.append("Top increases in acute hepatitis deaths:")
summary_lines.append(change.sort_values(ascending=False).head(5).to_string())
summary_lines.append("")
summary_lines.append("Top decreases in acute hepatitis deaths:")
summary_lines.append(change.sort_values().head(5).to_string())
summary_lines.append("")

# LIVER CANCER ANALYSIS
print("\n=== Liver Cancer Dataset Analysis ===")
summary_lines.append("=== Liver Cancer Dataset Analysis ===")
summary_lines.append("RStudio handles liver cancer EDA, probability comparison, and chi-square analysis.")
summary_lines.append("Python keeps only the predictive model for liver cancer.")
summary_lines.append("")

# 5. DATA DICTIONARY
dict_rows = [
    {"dataset": "hepatitis_c", "field": c, "dtype": str(hepData[c].dtype), "note": "cleaned field"}
    for c in hepData.columns
] + [
    {"dataset": "cause_of_deaths", "field": c, "dtype": str(deaData[c].dtype), "note": "cleaned field"}
    for c in deaData.columns
] + [
    {"dataset": "liver_cancer", "field": c, "dtype": str(cancerData[c].dtype), "note": "cleaned field"}
    for c in cancerData.columns
]
pd.DataFrame(dict_rows).to_csv(PROCESSED_DIR / "data_dictionary.csv", index=False)

# 6. WRITE SUMMARY
write_summary(summary_lines)

print("\nPipeline complete.")
print(f"Cleaned CSVs saved in: {PROCESSED_DIR}")
print(f"Plots saved in: {PLOTS_DIR}")
print(f"SQLite database saved at: {DB_PATH}")
print(f"Summary saved at: {SUMMARY_PATH}")
