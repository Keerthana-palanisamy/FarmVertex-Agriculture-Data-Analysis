
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset path - all files are in the same folder
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "agriculture_data.csv"

sns.set_theme(style="whitegrid")


# 1. Load Dataset
def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError("agriculture_data.csv file not found!")

    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()

    return df


# 2. Data Cleaning
def clean_dataset(df):

    required = ["fiscal_year", "crop", "production"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Required column missing: {col}")

    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Convert numeric columns
    for col in ["area", "production", "crop_yield"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove missing important values
    df = df.dropna(subset=["fiscal_year", "crop", "production"])

    # Remove negative production
    df = df[df["production"] >= 0]

    # Select district column
    if "district_as_per_lgd" in df.columns:
        df["district"] = df["district_as_per_lgd"]

        if "district_as_per_source" in df.columns:
            df["district"] = df["district"].fillna(
                df["district_as_per_source"]
            )

    elif "district_as_per_source" in df.columns:
        df["district"] = df["district_as_per_source"]

    else:
        df["district"] = "Unknown"

    df = df.dropna(subset=["district"])
    df = df[df["district"].astype(str).str.strip() != ""]

    print("\nData Cleaning Completed!")
    print("Remaining Records:", len(df))

    return df


# 3. Data Analysis
def display_summary(df):

    print("\n========== AGRICULTURE DATA ANALYSIS ==========")

    print("\nDATASET OVERVIEW")
    print("Total Records:", len(df))
    print("Total Districts:", df["district"].nunique())
    print("Total Crops:", df["crop"].nunique())
    print("Total Years:", df["fiscal_year"].nunique())

    print("\nTOTAL PRODUCTION")
    print(f"{df['production'].sum():,.2f}")

    district = df.groupby("district")["production"].sum()
    crop = df.groupby("crop")["production"].sum()
    year = df.groupby("fiscal_year", sort=False)["production"].sum()

    print("\nKEY OBSERVATIONS")
    print("Highest Production District:", district.idxmax())
    print("Highest Production Crop:", crop.idxmax())
    print("Highest Production Year:", year.idxmax())

    if "area" in df.columns:
        print("\nTotal Cultivated Area:")
        print(f"{df['area'].sum():,.2f}")


# 4. Data Visualization
def show_charts(df):

    # Chart 1: District-wise Production
    district_data = (
        df.groupby("district")["production"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(data=district_data, x="production", y="district")
    plt.title("Top 10 Districts by Production")
    plt.xlabel("Production")
    plt.ylabel("District")
    plt.tight_layout()

    # Chart 2: Crop-wise Production
    crop_data = (
        df.groupby("crop")["production"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(data=crop_data, x="production", y="crop")
    plt.title("Top 10 Crops by Production")
    plt.xlabel("Production")
    plt.ylabel("Crop")
    plt.tight_layout()

    # Chart 3: Year-wise Production
    year_data = (
        df.groupby("fiscal_year", as_index=False, sort=False)["production"]
        .sum()
    )

    plt.figure(figsize=(10, 5))
    sns.lineplot(
        data=year_data,
        x="fiscal_year",
        y="production",
        marker="o"
    )
    plt.title("Year-wise Agricultural Production")
    plt.xlabel("Fiscal Year")
    plt.ylabel("Production")
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Display charts
    plt.show()


# 5. Main Function
def main():

    print("\nLoading Agriculture Dataset...")

    raw_df = load_dataset()

    print("\nORIGINAL DATASET")
    print("Rows:", len(raw_df))
    print("Columns:", len(raw_df.columns))

    print("\nMISSING VALUES BEFORE CLEANING")
    print(raw_df.isnull().sum())

    cleaned_df = clean_dataset(raw_df)

    print("\nMISSING VALUES AFTER CLEANING")
    print(cleaned_df.isnull().sum())

    display_summary(cleaned_df)

    print("\nDisplaying Charts...")
    show_charts(cleaned_df)

    print("\nAnalysis Completed Successfully!")


if __name__ == "__main__":
    main()
