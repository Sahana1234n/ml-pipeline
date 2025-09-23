import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import logging
import yaml

#ensure "logs" directory exists
log_dir = "logs"
os.makedirs(log_dir , exist_ok=True)

#setting up log configuration

logger = logging.getLogger("feature_engineering")
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir , "feature_engineering.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path:str) -> dict:
    try:
        with open (params_path , 'r') as file:
            params = yaml.safe_load(file)
        logger.debug("Params retrived from %s",params_path)
        return params
    except FileNotFoundError as e:
        logger.error("File not found %s",e)
        raise
    except Exception as e:
        logger.error("Unexpected error %s",e)


def load_data(file_path:str)->pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        df.fillna("",inplace=True)
        logger.debug("Data loaded and na filled from %s",file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error("Failed to parse data %s",e)
        raise
    except Exception as e:
        logger.error("Unexpected error occured during data loading %s",e)
        raise

def apply_tfidf(train_data : pd.DataFrame , test_data :pd.DataFrame , max_features:int) -> tuple:
    try:
        vectorizer = TfidfVectorizer(max_features=max_features)


        X_train_vectorized = vectorizer.fit_transform(train_data['text'])   
        X_test_vectorized = vectorizer.transform(test_data['text'])

        train_df = pd.DataFrame(X_train_vectorized.toarray())
        train_df['label'] = train_data['target'].values

        test_df = pd.DataFrame(X_test_vectorized.toarray())
        test_df['label'] = test_data['target'].values

        logger.debug("applied tfidf ")
        return train_df , test_df , vectorizer

    except Exception as e:
        logger.error("Error occured during tfidf transformation %s",e)

def save_data(df:pd.DataFrame , file_path:str) -> None:
    try:
        os.makedirs(os.path.dirname(file_path),exist_ok=True)
        df.to_csv(file_path , index=False)
        logger.debug("Data saved %s",file_path)
    except Exception as e:
        logger.error("Unexpected error occured during saving the data %s" , e)
        raise

def main():
    try:
        params = load_params(params_path="params.yaml")
        max_features = params['feature_engineering']['max_features']


        # max_features = 50

        train_data = load_data(r"C:\mlops\ml-pipeline\data\interim\train_processed.csv")   
        test_data = load_data(r"C:\mlops\ml-pipeline\data\interim\test_processed.csv")    

        train_df , test_df , vectorizer  = apply_tfidf(train_data, test_data , max_features)

        save_data(train_df , os.path.join("./data","processed" ,"train_tfidf.csv"))    
        save_data(test_df , os.path.join ("./data","processed","test_tfidf.csv"))
    except Exception as e:
        logger.debug("failed to complete the feature engineering process %s",e)
        raise

if __name__ == "__main__":    
    main()        


