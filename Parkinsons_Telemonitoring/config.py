# config.py
"""
The project's treasure map.
All the important file paths and secret lists are kept here so we don't have to go hunting for them later.
"""
# The X that marks the spot for our data.
DATA_PATH = '/content/parkinsons_updrs.csv'

# A list of columns that are a bit too dramatic. A log transform should help them chill out.
LOG_TRANSFORM_COLS = ['Jitter(Abs)', 'Shimmer:APQ11', 'NHR']

# The chosen ones. After a fierce battle with multicollinearity, these features emerged victorious.
FINAL_FEATURES = [
    'sex',
    'motor_UPDRS',
    'Jitter(Abs)',
    'NHR',
    'RPDE',
    'DFA',
    'PPE'
]