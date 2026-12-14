import os
import pandas as pd

file = r"Dataset\final_data\train\dico_nli_train_track1_participant_labeled.csv"

train_data = {"premise": [], "hypothesis": [], "label": []}

df = pd.read_csv(file)
        
train_data["premise"] += list(df.loc[:, "text1"])
train_data["hypothesis"] += list(df.loc[:, "text2"])
train_data["label"] += list(df.loc[:, "label"])

pd.DataFrame(train_data).to_csv(r"dataset\train_data.csv", index = False, encoding = "utf-8")