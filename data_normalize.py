import pandas as pd  # Use pandas tables to read, clean, display, and save data.


def normalize(df: pd.DataFrame):  # Receive a pandas table and return the cleaned table with grouped quality.
    # find all missing values:
    df = df.replace(r"^\s*$", pd.NA, regex=True)  # Treat empty strings and strings containing only spaces as missing values.
    # cols = df.columns.tolist()  # all columns are numerical
    df = df.apply(pd.to_numeric, errors="coerce")  # Convert every column to numbers; invalid text becomes a missing value.
    print("missing values:\n", df.isna().sum())  # Print the number of missing values in each column.

    print("Duplicates:", df.duplicated().sum(), '\n')  # Count repeated rows before removing them.
    df = df.drop_duplicates()  # Keep one copy of each identical row.

    # to see outliers
    print(df.describe(include="all").to_string())  # Print counts, means, standard deviations, minimums, quartiles, and maximums.

    # Divide quality into 3 classes
    def group_quality(q):  # Convert one original quality score into a class name.
        if q <= 5:  # Scores of 5 or below belong to the low class.
            return "low"  # Return the low class name.
        elif q == 6:  # A score of exactly 6 belongs to the medium class.
            return "medium"  # Return the medium class name.
        else:  # Use this branch when the earlier condition was not met.
            return "high"  # Return the high class name for the remaining scores.

    df["quality"] = df["quality"].apply(group_quality)  # Apply the grouping function to each quality score.
    print(df["quality"].isna().sum())  # Print how many quality values are missing after grouping.
    print(df["quality"].value_counts())  # Print how many wines belong to each quality class.

    return df  # Give the cleaned table back to the calling function.
