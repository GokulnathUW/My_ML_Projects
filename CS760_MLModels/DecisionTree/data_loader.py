# data_loader.py
"""
Our trusty data Sherpa, guiding the raw data from the treacherous .txt files 
into the safe haven of pandas DataFrames.
"""
import pandas as pd

def load_all_datasets():
    """Loads all the datasets mentioned in the notebook."""
    datasets = {}
    
    print("Loading datasets... Please wait while we wrangle the text files.")
    
    # Let's read each file one by one.
    # The names=['x1', 'x2', 'y'] is like giving name tags at a party.
    datasets['D1'] = pd.read_csv("D1.txt", sep=" ", names=['x1', 'x2', 'y'])
    datasets['D2'] = pd.read_csv("D2.txt", sep=" ", names=['x1', 'x2', 'y'])
    datasets['Druns'] = pd.read_csv("Druns.txt", sep=" ", names=['x1', 'x2', 'y'])
    datasets['D3leaves'] = pd.read_csv("D3leaves.txt", sep=" ", names=['x1', 'x2', 'y'])
    
    print("All datasets loaded successfully!")
    return datasets