"""Calculate MOS statistics from a CSV file."""
import pandas as pd
import argparse

parser = argparse.ArgumentParser(description='Compute mean and standard deviation of CSV MOS scores')

parser.add_argument('csv_path', type=str, help='CSV file path')

args = parser.parse_args()

df = pd.read_csv(args.csv_path)
print("Mean:", df['mos'].mean())
print("Std:", df['mos'].std())
