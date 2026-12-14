"""用訓練好的 3D CNN 在官方 dev set 上算 Weighted F1 / SoftCons / HardCons"""
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from model import Direction3DCNN
from train import (
    BATCH_SIZE, LABEL_TO_TENSOR, MODEL_NAME, SAVE_PATH,
    bidirectionalPredictionDataset, build_word_embedder, predict,
)

DEV_PATH = r"Dataset\final_data\dev\dico_nli_dev_track1_reference.csv"
OUTPUT_PATH = "dev_predictions.csv"

ID_TO_LABEL = {i: label for label, i in LABEL_TO_TENSOR.items()}
# 與官方 scorer 相同：NEGATIVE_OTHER 沒有反向標籤
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}


def consistency(df, preds):
    pred = dict(zip(df["instance_id"], preds))
    gold = dict(zip(df["instance_id"], df["label"]))
    seen, total, soft, hard = set(), 0, 0, 0

    for a, b, label in zip(df["instance_id"], df["reverse_pair_id"], df["label"]):
        if label not in REVERSE or a in seen:
            continue
        seen.update([a, b])          # 一組只算一次
        total += 1
        soft += pred[a] in REVERSE and pred[b] == REVERSE[pred[a]]
        hard += pred[a] == gold[a] and pred[b] == gold[b]

    return soft / total, hard / total, total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    table = (AutoModel.from_pretrained(MODEL_NAME)
             .get_input_embeddings().weight.detach().float().clone())
    dim = table.size(1)

    df = pd.read_csv(DEV_PATH, keep_default_na=False)
    df = df.rename(columns={"text1": "premise", "text2": "hypothesis"})
    dataset = bidirectionalPredictionDataset(df, build_word_embedder(tokenizer, table), dim)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)   # 不能 shuffle

    model = Direction3DCNN(input_dim=dim).to(device)
    checkpoint = torch.load(SAVE_PATH, map_location=device)
    model.load_state_dict(checkpoint["model"])

    ids, golds = predict(model, loader, device)
    preds = [ID_TO_LABEL[i] for i in ids]
    soft, hard, total = consistency(df, preds)

    print(f"Weighted F1 : {f1_score(golds, ids, average='weighted'):.4f}")
    print(f"SoftCons    : {soft:.4f}")
    print(f"HardCons    : {hard:.4f}   ({total} 組)")

    pd.DataFrame({"instance_id": df["instance_id"], "label": preds}).to_csv(
        OUTPUT_PATH, index=False)


if __name__ == "__main__":
    main()