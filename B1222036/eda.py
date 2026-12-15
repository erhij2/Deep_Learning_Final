import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dico_nli_train_track1_participant_labeled.csv")

label_counts = df["label"].value_counts()
print(label_counts)

plt.figure(figsize=(9, 5))
bars = plt.bar(
    label_counts.index,
    label_counts.values,
    color="#F4A6C1",  #Chatgpt: find the color i want
    edgecolor="#D97A9E",
    width=0.65
)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 10,
        f"{int(height)}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

plt.xlabel("Semantic Relation")
plt.ylabel("Number of Samples")
plt.ylim(0, max(label_counts.values))

plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt

# chatgpt: 計算單字數 
df["text1_length"] = df["text1"].str.split().str.len()
df["text2_length"] = df["text2"].str.split().str.len()

lengths = np.arange(1, 10)

count1 = (
    df["text1_length"]
    .clip(upper=9)
    .value_counts()
    .reindex(lengths, fill_value=0)
)

count2 = (
    df["text2_length"]
    .clip(upper=9)
    .value_counts()
    .reindex(lengths, fill_value=0)
)

plt.figure(figsize=(9, 5))

width = 0.4

bars1 = plt.bar(
    lengths - width / 2,
    count1.values,
    width=width,
    color="#F4A6C1",#Chatgpt: find the color i want
    label="Premise"
)

bars2 = plt.bar(
    lengths + width / 2,
    count2.values,
    width=width,
    color="#A9C7E8",#Chatgpt: find the color i want
    label="Hypothesis"
)
plt.bar_label(bars1, padding=3, fontsize=9)
plt.bar_label(bars2, padding=3, fontsize=9)

plt.ylim(0, max(count1.max(), count2.max()) * 1.15)
plt.xlabel("Number of Words")
plt.ylabel("Number of Samples")

plt.xticks(lengths, ["1", "2", "3", "4", "5", "6", "7", "8", "8+"])
plt.xlim(0.5, 9.5)
plt.legend(frameon=False)
plt.show()
