"""DiCo-NLI：模型、訓練、評估、輸出 submission 全部在這一個檔案

train      : Dataset\train_data.csv
validation : dev track1（挑 best epoch、early stopping）
"""
import copy
import os
import zipfile

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, set_seed

TRAIN_PATH = os.path.join("Dataset", "train_data.csv")
DEV_PATHS = {
    n: os.path.join("Dataset", "final_data", "dev", f"dico_nli_dev_track{n}_reference.csv")
    for n in (1, 2, 3, 4)
}
VAL_TRACK = 1                        # 用哪個 track 當 validation
SAVE_PATH = "best_cnn3d_dropout.pt"  # 另存，方便和上一版比較
OUTPUT_DIR = "submissions_dropout"
MODEL_NAME = "microsoft/deberta-v3-base"

EPOCHS = 100
PATIENCE = 20
BATCH_SIZE = 16
LR = 3.82e-04
WEIGHT_DECAY = 1.1e-3
MAX_WORDS = 15
SEED = 42
DROPOUT = 0.4                        # 全模型共用，可試 0.3 / 0.5

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
REVERSE = [0, 2, 1, 3]               # FORWARD <-> BACKWARD


# ---------------------------------------------------------------- model
class Direction3DCNN(nn.Module):
    def __init__(self, input_dim=768, proj_dim=128, channels=128,
                 num_labels=4, dropout=0.4, num_heads=4):
        super().__init__()
        self.project = nn.Linear(input_dim, proj_dim)

        # premise -> hypothesis 的單向 attention
        self.attn = nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.compose = nn.Sequential(nn.Linear(proj_dim * 4, proj_dim), nn.GELU(),
                                     nn.Dropout(dropout))
        self.norm = nn.LayerNorm(proj_dim)

        self.conv1 = nn.Conv3d(1, channels, (3, 3, proj_dim), padding=(1, 1, 0))
        self.conv2 = nn.Conv3d(channels, channels, (3, 3, 1), padding=(1, 1, 0))
        self.conv3 = nn.Conv3d(channels, channels, (3, 3, 1), padding=(1, 1, 0))

        self.fuse = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_labels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, matrix, mask):
        x = self.project(self.dropout(matrix))               # (B, 2, 15, proj)
        p, h = x[:, 0], x[:, 1]

        context, _ = self.attn(p, h, h, key_padding_mask=mask[:, 1] == 0,
                               need_weights=False)
        # p - context：premise 有、但 hypothesis 對不到的部分
        p = self.norm(p + self.compose(
            torch.cat([p, context, p - context, p * context], dim=-1)))

        x = torch.stack([p, h], dim=1)                       # (B, 2, 15, proj)
        x = (x * mask.unsqueeze(-1)).unsqueeze(1)            # (B, 1, 2, 15, proj)
        m = mask.unsqueeze(1)                                # (B, 1, 2, 15)

        x = self.dropout(F.gelu(self.conv1(x)).squeeze(-1)) * m
        x = self.dropout(F.gelu(self.conv2(x.unsqueeze(-1))).squeeze(-1)) * m
        x = F.gelu(self.conv3(x.unsqueeze(-1))).squeeze(-1)

        x = x.masked_fill(m == 0, -1e4).max(dim=-1).values   # (B, C, 2)
        z = F.gelu(x[:, :, 0] + self.fuse(x[:, :, 1]))
        return self.ffn(z)


# ---------------------------------------------------------------- data
def load_csv(path):
    # keep_default_na=False: "None"、"NA" 這類片語保留為文字
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    return df.rename(columns={"text1": "premise", "text2": "hypothesis"})


def pair_key(premise, hypothesis):
    """不分順序、不分大小寫的配對 key"""
    return tuple(sorted([str(premise).lower().strip(), str(hypothesis).lower().strip()]))


def load_train(dev_sets):
    df = load_csv(TRAIN_PATH)
    valid = (df["premise"].astype(str).str.strip() != "") & (df["hypothesis"].astype(str).str.strip() != "")
    df = df[valid]

    # 和 dev 相同的配對（含反向）不拿來訓練
    dev_keys = {pair_key(p, h) for d in dev_sets.values()
                for p, h in zip(d["premise"], d["hypothesis"])}
    keep = [pair_key(p, h) not in dev_keys for p, h in zip(df["premise"], df["hypothesis"])]
    print(f"移除 {len(keep) - sum(keep)} 筆和 dev 重複的配對")
    return df[keep].reset_index(drop=True)


def build_dataset(df, tokenizer, table, cache):
    """一個詞 -> 一個向量（詞被切成多個 subword 時取平均）"""
    matrix = torch.zeros(len(df), 2, MAX_WORDS, table.size(1))
    mask = torch.zeros(len(df), 2, MAX_WORDS)

    for i, pair in enumerate(zip(df["premise"].astype(str), df["hypothesis"].astype(str))):
        for d, sentence in enumerate(pair):
            for j, word in enumerate(sentence.split()[:MAX_WORDS]):
                if word not in cache:
                    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
                    cache[word] = table[ids or [tokenizer.unk_token_id]].mean(dim=0)
                matrix[i, d, j] = cache[word]
                mask[i, d, j] = 1

    labels = torch.tensor([LABELS.index(x) for x in df["label"]], dtype=torch.long)
    return TensorDataset(matrix, mask, labels)


# ---------------------------------------------------------------- loss / metrics
def combined_loss(model, matrix, mask, labels):
    """0.1 * CE - 0.2 * soft consistency - 0.8 * hard consistency"""
    logits_ab = model(matrix, mask)
    logits_ba = model(matrix.flip(1), mask.flip(1))          # premise / hypothesis 對調

    log_p = F.log_softmax(logits_ab, dim=-1)
    log_q = F.log_softmax(logits_ba, dim=-1)[:, REVERSE]
    joint = log_p + log_q

    soft = torch.logsumexp(joint[:, :3], dim=-1)
    hard = joint.gather(1, labels[:, None]).squeeze(1)
    class_mask = (labels != 3).float()                       # NEGATIVE_OTHER 只算 CE

    ce = F.cross_entropy(logits_ab, labels, reduction="none")
    ce_weight = torch.where(labels == 3, 1.0, 0.1)
    return (ce_weight * ce - 0.2 * class_mask * soft - 0.8 * class_mask * hard).mean()

def predict(model, dataset, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for matrix, mask, _ in DataLoader(dataset, batch_size=BATCH_SIZE):
            logits = model(matrix.to(device), mask.to(device))
            preds += logits.argmax(dim=-1).cpu().tolist()
    return preds


def scores(df, preds):
    """Weighted F1 / SoftCons / HardCons；配對依據是 reverse_pair_id"""
    gold = [LABELS.index(x) for x in df["label"]]
    index = {x: i for i, x in enumerate(df["instance_id"])}
    soft, hard = [], []
    for i, partner in enumerate(df["reverse_pair_id"]):
        if gold[i] == 3:
            continue
        j = index[partner]
        if i < j:                                            # 每組只算一次
            soft.append(preds[i] != 3 and REVERSE[preds[i]] == preds[j])
            hard.append(preds[i] == gold[i] and preds[j] == gold[j])
    return {
        "Weighted F1": f1_score(gold, preds, average="weighted", zero_division=0),
        "SoftCons": sum(soft) / len(soft),
        "HardCons": sum(hard) / len(hard),
    }


# ---------------------------------------------------------------- main
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    # 只拿 DeBERTa 的詞向量表
    table = (AutoModel.from_pretrained(MODEL_NAME)
             .get_input_embeddings().weight.detach().float().clone())

    dev_sets = {n: load_csv(path) for n, path in DEV_PATHS.items()}
    train_df = load_train(dev_sets)
    val_df = dev_sets[VAL_TRACK]
    print(f"train={len(train_df)}  val={len(val_df)} (dev track{VAL_TRACK})")

    cache = {}
    train_set = build_dataset(train_df, tokenizer, table, cache)
    dev_data = {n: build_dataset(d, tokenizer, table, cache) for n, d in dev_sets.items()}
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)

    model = Direction3DCNN(input_dim=table.size(1), dropout=DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_f1, best_state, wait = -1.0, None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False):
            matrix, mask, labels = (x.to(device) for x in batch)
            optimizer.zero_grad()
            loss = combined_loss(model, matrix, mask, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        train_f1 = f1_score(train_set.tensors[2].tolist(),
                            predict(model, train_set, device), average="weighted")
        val = scores(val_df, predict(model, dev_data[VAL_TRACK], device))
        f1 = val["Weighted F1"]
        print(f"epoch {epoch:3d}  loss={total_loss / len(train_loader):.4f}  "
              f"train F1={train_f1:.4f}  val F1={f1:.4f}  "
              f"SoftCons={val['SoftCons']:.4f}  HardCons={val['HardCons']:.4f}")

        if f1 > best_f1:
            best_f1, wait = f1, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "epoch": epoch, "val_f1": f1}, SAVE_PATH)
            print(f"  -> saved (best val F1={f1:.4f})")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    print(f"\nbest val F1 = {best_f1:.4f}，模型存在 {SAVE_PATH}")

    summary = {}
    for n, df in dev_sets.items():
        preds = predict(model, dev_data[n], device)
        summary[f"track{n}"] = scores(df, preds)

        if n == VAL_TRACK:
            print(classification_report(
                [LABELS.index(x) for x in df["label"]], preds,
                labels=list(range(4)), target_names=LABELS, digits=4, zero_division=0))

        # submission：submissions/trackN.zip，裡面是 predictions.csv
        os.makedirs(os.path.join(OUTPUT_DIR, f"track{n}"), exist_ok=True)
        csv_path = os.path.join(OUTPUT_DIR, f"track{n}", "predictions.csv")
        pd.DataFrame({"instance_id": df["instance_id"],
                      "label": [LABELS[i] for i in preds]}).to_csv(csv_path, index=False)
        with zipfile.ZipFile(os.path.join(OUTPUT_DIR, f"track{n}.zip"), "w",
                             zipfile.ZIP_DEFLATED) as z:
            z.write(csv_path, "predictions.csv")

    print("\n=== dev ===")
    print(pd.DataFrame(summary).T.to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()