import pandas as pd
import pybaseball as pb

class PitchData():
    def __init__(self,dataframe):
        """
        Initializes the DataFrameProcessor with a pandas DataFrame.

        Args:
            dataframe (pd.DataFrame): The DataFrame to be processed.
        """
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        self.df = dataframe
    
    def __getattribute__(self, name):
        pass

    def get_data_by_pitcher(self,pitcher_id):
        pass