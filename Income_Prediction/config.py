# config.py
"""
The project's sacred scrolls.
All our magic numbers and secret paths are stored here to keep the other files from getting cluttered.
"""
# Points to the treasure chest, also known as the data file.
DATA_PATH = '/content/adult_data.csv'

# Giving names to the columns because 'column_0' is just plain rude.
COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week',
    'native-country', 'target'
]

# A list of columns that need to be put on the same scale, so they play nice together.
NORMALIZATION_COLS = ['age', 'fnlwgt', 'education-num']