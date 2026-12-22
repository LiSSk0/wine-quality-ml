import os  # Use operating-system settings, including TensorFlow environment variables.
import warnings  # Control which Python warning messages are displayed.
import logging  # Control messages written by Python loggers.

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Hide TensorFlow INFO and WARNING messages before TensorFlow is imported.
warnings.filterwarnings('ignore')  # Hide Python warnings in the console; this does not fix their causes.
logging.getLogger('tensorflow').setLevel(logging.ERROR)  # Show only ERROR messages from the TensorFlow Python logger.

import pandas as pd  # Use pandas tables to read, clean, display, and save data.
from data_normalize import normalize  # Import our data-cleaning and quality-grouping function.
from data_preprocessing import preprocessing  # Import our function that splits data, runs models, and saves results.


def main():  # Load the wine data, clean it, and run training and evaluation.
    df = pd.read_csv('redwine_data.csv', sep=';')  # Read the dataset; a semicolon separates the values in this file.
    print(df.head())  # Show the first five rows to check that the data loaded correctly.
    df = normalize(df)  # Clean the data and replace quality scores with low, medium, and high.
    preprocessing(df)  # Split the cleaned data, train baseline models, tune them, and save results.


if __name__ == '__main__':  # Run main only when this file is started directly, not when it is imported.
    main()  # Start the project.
