import pandas as pd
import numpy as np 
from sklearn.preprocessing import StandardScaler
from loggger import get_logger
class PreProcessedData:
    def __init__(self):
        self.data = None
        self.columns_data = None
        self.labels = None
        self.n_labels = None
        self.logg = get_logger(__name__)

    def pre_process(self):   
        try:
            self.data=pd.read_parquet("ml_model\\data\\downcasted.parquet")
            # attributes
            self.labels = self.data["Label"].unique()
            self.n_labels = self.data["Label"].nunique()
            num_cols = (
                self.data
                .select_dtypes(include=["float32", "int8", "int32", "int16", "int64"])
                .columns.drop('Protocol')
            )

            # standardizing data 5000 at a  time because data is to big for ram to handel at once
            ss=StandardScaler()
            chunk=5000
            for i in range(0, len(self.data), chunk):
                X = self.data.iloc[i:i+chunk][num_cols].values
                ss.partial_fit(X)
            scaled_data = []
            for i in range(0, len(self.data), chunk):
                X = self.data.iloc[i:i+chunk][num_cols].values
                X_scaled = ss.transform(X)
                scaled_data.append(X_scaled)    


            scaled_data = np.vstack(scaled_data) 
            num_cols = self.data.select_dtypes(include=["float32" ,"int8" ,"int32" ,"int16","int64"]).columns.drop('Protocol')


            self.data.loc[:, num_cols] = scaled_data  
            #labeling data
            self.data["Label"]=np.where(self.data["Label"]=="Benign",0,1)

            self.data.to_parquet("ml_model\\data\\scaled_data.parquet")
            self.logg.info("Scaled data to 'scaled_data.parquet' file without Ram explosion   to path ml_model\\data\\scaled_dataset.parquet but may still contain infinite values")
            return self.data

        except Exception as e:
            self.logg.error("An error occurred while preprocessing the data: %s", e)
            print("An error occurred while preprocessing the data: %s", e)
            return None
