import os 
import logging 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import nltk
import re

nltk.download('stopwords')
nltk.download('punkt')

# ensure the "logs" directory exists
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

# setting up logger
logger = logging.getLogger("preprocessing")
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, "preprocessing.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s ")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def transform_text(text):
    """
    Transforms the input text by converting it to lowercase, 
    removing punctuations and stopwords
    """
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)   # keep only alphabets
    text = re.sub(r"\s+", " ", text)         # normalize spaces
    tokens = nltk.word_tokenize(text)
    tokens = [stemmer.stem(word) for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(tokens)


def preprocess_df(df, text_column='text', target_column='target'):
    try:
        logger.debug("starting preprocessing for dataframe")

        # remove duplicates and force deep copy
        df = df.drop_duplicates(keep='first').copy()
        logger.debug("duplicate values removed")

        # encode target column safely
        encoder = LabelEncoder()
        df.loc[:, target_column] = encoder.fit_transform(df[target_column])
        logger.debug("target column encoded")

        # apply text transformation safely
        df.loc[:, text_column] = df[text_column].apply(transform_text)
        logger.debug("text column transformed")

        return df

    except KeyError as e:
        logger.error("column not found %s", e)
        raise
    except Exception as e:
        logger.error("Unexpected error during preprocessing %s", e)
        raise



def main(text_column='text', target_column='target'):
    try:
        # use raw string for Windows path
        train_data = pd.read_csv(r"C:\mlops\ml-pipeline\data\raw\train.csv")
        test_data = pd.read_csv(r"C:\mlops\ml-pipeline\data\raw\test.csv")
        logger.debug("Data loaded properly")

        # transform the data separately
        train_preprocessed_data = preprocess_df(train_data, text_column, target_column)
        test_preprocessed_data = preprocess_df(test_data, text_column, target_column)

        # store processed data
        data_path = os.path.join("./data", "interim")
        os.makedirs(data_path, exist_ok=True)

        train_preprocessed_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        test_preprocessed_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)

        logger.debug("processed data is saved to %s", data_path)

    except FileNotFoundError as e:
        logger.error("file not found %s", e)
    except pd.errors.EmptyDataError as e:
        logger.error("no data %s", e)
    except Exception as e:
        logger.error("failed to complete data transformation %s", e)


if __name__ == '__main__':
    main()
