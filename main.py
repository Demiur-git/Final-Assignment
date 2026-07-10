import pandas as pd
from src.m1_data_processing import load_data, clean_data, extract_time_features, create_features, generate_report

pd.set_option('display.max_columns', None)
df = load_data()
generate_report(df)
df = clean_data(df)
df = extract_time_features(df)
df = create_features(df)
