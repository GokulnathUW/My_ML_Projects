# config.py
"""
The DJ's booth for our project.
All our important settings and file paths are stored here.
"""

# The path to our dataset of awesome music.
DATA_PATH = '/content/genres_v2.csv'

# Columns to drop because they're not part of the band.
# These are mostly IDs, URLs, or redundant info.
COLUMNS_TO_DROP = [
    'uri', 'type', 'id', 'track_href', 'analysis_url', 
    'song_name', 'Unnamed: 0', 'title'
]