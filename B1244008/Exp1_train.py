import copy
import os

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, set_seed

from evaluation import evaluate, read_csv
from model import Direction3DCNN

TRAIN_PATH = r"Dataset\train_data.csv"
SAVE_PATH = "best_cnn3d_all.pt"
# dev 只當 test：訓練和挑 epoch 都不使用它
TEST_PATHS = {
    n: rf"Dataset\final_data\dev\dico_nli_dev_track{n}_reference.csv" for n in (1, 2, 3, 4)
}
TEST_PRED_DIR = "test_predictions"
MODEL_NAME = "microsoft/deberta-v3-base"

EPOCHS = 100
PATIENCE = 20
BATCH_SIZE = 16
LR = 3.82e-04
WEIGHT_DECAY = 1.1e-3
MAX_WORDS = 15      # 最長的句子是 15 個詞
VAL_SIZE = 0.2
SEED = 42
REVERSE = [0, 2, 1, 3]   # FORWARD <-> BACKWARD

LABEL_TO_TENSOR = {
    "EQUIVALENCE": 0,
    "FORWARD_ENTAILMENT": 1,
    "BACKWARD_ENTAILMENT": 2,
    "NEGATIVE_OTHER": 3,
}


def build_word_embedder(tokenizer, table):
    """一個詞 -> 一個向量（詞被切成多個 subword 時取平均）"""
    cache = {}

    def embed(word):
        if word not in cache:
            ids = tokenizer(word, add_special_tokens=False)["input_ids"]
            ids = ids or [tokenizer.unk_token_id]
            cache[word] = table[ids].mean(dim=0)
        return cache[word]

    return embed

class bidirectionalPredictionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, embed, dim: int, max_words: int = MAX_WORDS):
        super().__init__()
        n = len(df)
        self.matrix = torch.zeros(n, 2, max_words, dim)
        self.mask = torch.zeros(n, 2, max_words)
        self.word_feats = torch.zeros(n, 2, max_words, 3)
        self.sent_feats = torch.zeros(n, 4)

        pairs = zip(df["premise"].astype(str), df["hypothesis"].astype(str))
        for i, (premise, hypothesis) in enumerate(pairs):
            words = [s.split()[:max_words] for s in (premise, hypothesis)]
            lower = [[w.lower() for w in s] for s in words]

            for d in range(2):
                for j, word in enumerate(words[d]):
                    self.matrix[i, d, j] = embed(word)
                    self.mask[i, d, j] = 1

            # (15, 15) 兩句詞與詞的 cosine
            unit = torch.nn.functional.normalize(self.matrix[i], dim=-1)
            sim = unit[0] @ unit[1].T

            for d in range(2):
                other = 1 - d
                s = sim if d == 0 else sim.T
                best = s.masked_fill(self.mask[i, other] == 0, -1).max(dim=-1).values

                for j, word in enumerate(words[d]):
                    self.word_feats[i, d, j, 0] = float(lower[d][j] in lower[other])
                    self.word_feats[i, d, j, 1] = best[j]
                    self.word_feats[i, d, j, 2] = float(any(c.isdigit() for c in word))

                self.sent_feats[i, d] = len(words[d]) / max_words
                self.sent_feats[i, 2 + d] = (
                    self.word_feats[i, d, :, 0].sum() / max(len(words[d]), 1))

        self.labels = torch.tensor([LABEL_TO_TENSOR[x] for x in df["label"]], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "matrix": self.matrix[index],
            "mask": self.mask[index],
            "word_feats": self.word_feats[index],
            "sent_feats": self.sent_feats[index],
            "labels": self.labels[index],
        }


def pair_key(premise, hypothesis):
    """不分順序、不分大小寫的配對 key"""
    return tuple(sorted([str(premise).lower().strip(), str(hypothesis).lower().strip()]))


def split_train_val(path: str):
    # keep_default_na=False: phrases such as "None" or "NA" stay as text
    df = pd.read_csv(path, keep_default_na=False)
    df = df.rename(columns={"text1": "premise", "text2": "hypothesis"})

    # 空句子會讓 attention 產生 NaN，先濾掉
    valid = (df["premise"].astype(str).str.strip() != "") & (df["hypothesis"].astype(str).str.strip() != "")
    if not valid.all():
        print(f"略過 {(~valid).sum()} 筆空句子")
        df = df[valid].reset_index(drop=True)

    # 移除和 test 相同的配對（含反向），避免 test 資料出現在 train / val
    test_keys = set()
    for test_path in TEST_PATHS.values():
        test_df = pd.read_csv(test_path, keep_default_na=False)
        test_keys.update(map(pair_key, test_df["text1"], test_df["text2"]))
    overlap = pd.Series(
        [pair_key(p, h) in test_keys for p, h in zip(df["premise"], df["hypothesis"])],
        index=df.index,
    )
    print(f"移除 {overlap.sum()} 筆和 test 重複的配對")
    df = df[~overlap].reset_index(drop=True)

    # (A, B) 和 (B, A) 必須分在同一邊，否則會 data leakage
    if "pair_id" in df.columns:
        groups = df["pair_id"]
    else:
        groups = pd.Series(
            ["\t".join(sorted([str(p), str(h)]))
             for p, h in zip(df["premise"], df["hypothesis"])]
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED)
    train_idx, val_idx = next(splitter.split(df, groups=groups))
    return df.iloc[train_idx], df.iloc[val_idx]


def combined_loss(model, batch):
    """0.1 * CE - 0.2 * soft consistency - 0.8 * hard consistency"""
    labels = batch["labels"]
    m, k = batch["matrix"], batch["mask"]
    w, s = batch["word_feats"], batch["sent_feats"]

    logits_ab = model(m, k, w, s).logits
    # premise / hypothesis 對調
    logits_ba = model(m.flip(1), k.flip(1), w.flip(1), s[:, [1, 0, 3, 2]]).logits

    log_p = F.log_softmax(logits_ab, dim=-1)
    log_q = F.log_softmax(logits_ba, dim=-1)[:, REVERSE]     # q(Rev c)
    joint = log_p + log_q

    soft = torch.logsumexp(joint[:, :3], dim=-1)             # log sum p(c) q(Rev c)
    hard = joint.gather(1, labels[:, None]).squeeze(1)       # log p(y) q(Rev y)
    class_mask = (labels != 3).float()                       # NEGATIVE_OTHER 只算 CE

    ce = F.cross_entropy(logits_ab, labels, reduction="none")
    loss = 0.1 * ce - 0.2 * class_mask * soft - 0.8 * class_mask * hard
    return loss.mean()


def predict(model, loader, device):
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds += logits.argmax(dim=-1).cpu().tolist()
            golds += batch["labels"].cpu().tolist()
    return preds, golds


def run_test(model, embed, dim, device):
    """用最好的 checkpoint 在 dev（當作 test）上算三個官方指標"""
    os.makedirs(TEST_PRED_DIR, exist_ok=True)
    id_to_label = {v: k for k, v in LABEL_TO_TENSOR.items()}
    summary = {}

    for track, path in TEST_PATHS.items():
        ref = read_csv(path, ["instance_id", "reverse_pair_id", "label",
                              "text1", "text2", "text1_lang", "text2_lang"])
        data = ref.rename(columns={"text1": "premise", "text2": "hypothesis"})
        loader = DataLoader(
            bidirectionalPredictionDataset(data, embed, dim), batch_size=BATCH_SIZE
        )
        preds, _ = predict(model, loader, device)

        pred_df = pd.DataFrame({"instance_id": ref["instance_id"],
                                "label": [id_to_label[i] for i in preds]})
        pred_df.to_csv(os.path.join(TEST_PRED_DIR, f"track{track}.csv"), index=False)
        summary[f"track{track}"] = evaluate(ref, pred_df)[0]

    print("\n=== test (dev) ===")
    print(pd.DataFrame(summary).T.to_string(float_format="{:.4f}".format))


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    # 只拿 DeBERTa 的詞向量表
    embeddings = (AutoModel.from_pretrained(MODEL_NAME)
                  .get_input_embeddings().weight.detach().float().clone())

    train_df, val_df = split_train_val(TRAIN_PATH)
    print(f"train={len(train_df)}  val={len(val_df)}")

    embed = build_word_embedder(tokenizer, embeddings)
    dim = embeddings.size(1)

    train_loader = DataLoader(
        bidirectionalPredictionDataset(train_df, embed, dim),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        bidirectionalPredictionDataset(val_df, embed, dim), batch_size=BATCH_SIZE
    )

    model = Direction3DCNN(input_dim=dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
    )

    best_f1, best_state, wait = -1.0, None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        progress = tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False)
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = combined_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        preds, golds = predict(model, train_loader, device)
        train_f1 = f1_score(golds, preds, average="weighted")
        preds, golds = predict(model, val_loader, device)
        f1 = f1_score(golds, preds, average="weighted")
        print(f"epoch {epoch:3d}  loss={total_loss / len(train_loader):.4f}  "
              f"train F1={train_f1:.4f}  val F1={f1:.4f}")

        if f1 > best_f1:
            best_f1, wait = f1, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {"model": best_state, "lr": LR, "weight_decay": WEIGHT_DECAY,
                 "epoch": epoch, "val_f1": f1},
                SAVE_PATH,
            )
            print(f"  -> saved (best val F1={f1:.4f})")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"early stopping at epoch {epoch}")
                break

    # 用最好的那個 epoch 印出各類別表現
    model.load_state_dict(best_state)
    preds, golds = predict(model, val_loader, device)
    print(f"\nbest val F1 = {best_f1:.4f}，模型存在 {SAVE_PATH}")
    print(classification_report(
        golds, preds,
        labels=list(LABEL_TO_TENSOR.values()),
        target_names=list(LABEL_TO_TENSOR),
        digits=4,
        zero_division=0,
    ))

    # test 只在訓練全部結束後跑一次
    run_test(model, embed, dim, device)


if __name__ == "__main__":
    main()