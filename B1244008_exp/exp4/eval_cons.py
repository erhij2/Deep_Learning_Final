"""在官方 dev set 上算 Weighted F1 / SoftCons / HardCons，並輸出官方 scorer 用的預測檔"""
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from model import Direction3DCNN
from train import (
    BATCH_SIZE, LABEL_TO_TENSOR, MODEL_NAME, SAVE_PATH,
    bidirectionalPredictionDataset, build_word_embedder,
)

DEV_PATH = r"Dataset\final_data\dev\dico_nli_dev_track1_reference.csv"

ID_TO_LABEL = {i: label for label, i in LABEL_TO_TENSOR.items()}
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}


@torch.no_grad()
def run(model, loader, device):
    """回傳 (單向預測, 正反兩向投票的預測, 正確答案)"""
    model.eval()
    single, both, golds = [], [], []
    for batch in loader:
        golds += batch.pop("labels").tolist()
        m, k = batch["matrix"].to(device), batch["mask"].to(device)
        w, s = batch["word_feats"].to(device), batch["sent_feats"].to(device)

        ab = model(m, k, w, s).logits.log_softmax(-1)
        # premise / hypothesis 對調，四個輸入都要換
        ba = model(m.flip(1), k.flip(1), w.flip(1), s[:, [1, 0, 3, 2]]).logits.log_softmax(-1)

        single += ab.argmax(-1).cpu().tolist()
        both += (ab + ba[:, [0, 2, 1, 3]]).argmax(-1).cpu().tolist()
    return single, both, golds


def consistency(df, preds):
    pred = dict(zip(df["instance_id"], preds))
    gold = dict(zip(df["instance_id"], df["label"]))
    seen, total, soft, hard = set(), 0, 0, 0

    for a, b, label in zip(df["instance_id"], df["reverse_pair_id"], df["label"]):
        if label not in REVERSE or a in seen:
            continue
        seen.update([a, b])
        total += 1
        soft += pred[a] in REVERSE and pred[b] == REVERSE[pred[a]]
        hard += pred[a] == gold[a] and pred[b] == gold[b]

    return soft / total, hard / total, total


def report(name, df, ids, golds, output_path):
    preds = [ID_TO_LABEL[i] for i in ids]
    soft, hard, total = consistency(df, preds)

    print(f"\n[{name}]")
    print(f"Weighted F1 : {f1_score(golds, ids, average='weighted'):.4f}")
    print(f"SoftCons    : {soft:.4f}")
    print(f"HardCons    : {hard:.4f}   ({total} 組)")

    pd.DataFrame({"instance_id": df["instance_id"], "label": preds}).to_csv(
        output_path, index=False)
    print(f"預測檔：{output_path}")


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
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device)["model"])

    single, both, golds = run(model, loader, device)
    report("單向", df, single, golds, "dev_predictions.csv")
    report("正反投票", df, both, golds, "dev_predictions_both.csv")


if __name__ == "__main__":
    main()