
NEGATIVEFILE = './data/processedNegative.csv'
NEUTRALFILE = './data/processedNeutral.csv'
POSITIVEFILE = './data/processedPositive.csv'

URL_PATTERN = r"(?i)(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:com|org|net|io|fm|co|info|edu|gov|ly|me|uk|us|tv|app|dev|ai|biz|xyz|site|shop|store)\b(?:/\S*)?"  # http://, https://, www., example.com
HTML_PATTERN = r"<[^>]+>"                        # <p>Hello</p>
PUNCTUATION_PATTERN = r"[!-/:-@\[-`{-~]"         # hello!!! (ASCII punctuation)
EXTRA_SPACES_PATTERN = r"\s{2,}|^\s|\s$"         # "hello   world", leading/trailing spaces
UNWANTED_PATTERN = r"[^\x00-\x7F]"               # non-ASCII symbols such as emoji

ENRICH_TRAIN_FILE = "./enrich_data/twitter_training.csv"
ENRICH_VALIDATION_FILE = "./enrich_data/twitter_validation.csv"