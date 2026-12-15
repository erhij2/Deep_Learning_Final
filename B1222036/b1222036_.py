from pathlib import Path
import subprocess
import sys
import json
#chatgpt:官方評估程式會將計算完成的評估指標儲存在scores.json，所以需要使用json套件來讀取結果。
#json:https://docs.python.org/zh-tw/3/library/json.html
import csv
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
# confusion matrix(https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
# chatgpt建議把分類結果也算出來，但我不會，我找到: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
# ==========================================
ROOT = Path(
    r"C:\Users\LENOVO\Desktop\SemEval-2027-Task-2-DiCo-NLI\SemEval-2027-Task-2-DiCo-NLI-main"
)
KIT = ROOT / "starter_kit"

TRAIN = (
    ROOT / "final_data" / "train"
    / "dico_nli_train_track1_participant_labeled.csv"
)
DEV = (
    ROOT / "final_data" / "dev"
    / "dico_nli_dev_track1_participant_labeled.csv"
)
REFERENCE = (
    ROOT / "final_data" / "dev"
    / "dico_nli_dev_track1_reference.csv"
)
# ==========================================

MODEL = "bert-base-uncased"
#MODEL="albert-base-v2"
EPOCHS = 8
LEARNING_RATE = "9e-6"
BATCH_SIZE = 16
DROPOUT = 0.1
WEIGHT_DECAY = "1e-4"
MAX_LENGTH = 128
NEGATIVE_WEIGHT = 1.8 # weight for others https://medium.com/@rafaelnduarte/class-weight-smote-random-over-and-under-sampling-bca603378e02
SEED = 42

# ==========================================
#save data
EXPERIMENT_NAME = (
    f"bert_lr{LEARNING_RATE}_"
    f"bs{BATCH_SIZE}_"
    f"ep{EPOCHS}_"
    f"drop{DROPOUT}_"
    f"wd{WEIGHT_DECAY}_"
    f"nw{NEGATIVE_WEIGHT}_"
    f"seed{SEED}"
)

RESULTS_DIR = KIT / "results" / EXPERIMENT_NAME
SAVE_PATH = RESULTS_DIR / "saved_model"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# ==========================================
#處理命令參數 (https://opensourcedoc.com/common-lisp-programming/command-line-arguments/)
#control the parameters externally from main
command = [
    sys.executable,
    "-u",
    str(KIT / "main.py"),

    "--model_path", MODEL,
    "--tokenizer_path", MODEL,

    "--do_train",
    "--train_path", str(TRAIN),

    "--do_dev",
    "--dev_path", str(DEV),

    "--no-do_test",
    "--no-is_optuna_trial",

    "--seed", str(SEED),
    "--max_length", str(MAX_LENGTH),
    "--dropout", str(DROPOUT),

    "--warmup_pcrt", "0.1",
    "--lr", LEARNING_RATE,

    "--batch_size", str(BATCH_SIZE),
    "--wd", WEIGHT_DECAY,
    "--num_epochs", str(EPOCHS),

    "--results_dir", str(RESULTS_DIR),
    "--save_path", str(SAVE_PATH),
    "--reference_path", str(REFERENCE),
    "--negative_weight", str(NEGATIVE_WEIGHT),
]

# ==========================================
print(type(MODEL)) #確定一下自己用對個模型...

print("Starting BERT training...", flush=True)

import time

run_started = time.time()

subprocess.run(
    command,
    cwd=str(KIT),
    check=True
)

print("Training finished!")

# ==========================================

prediction_path = max(
    prediction_files,
    key=lambda p: p.stat().st_mtime
)

print("Prediction:", prediction_path)

# ==========================================

output_dir = RESULTS_DIR / "official_evaluation"

subprocess.run(
    [
        sys.executable,
        "-m",
        "evaluation_functions",
        "--gold", str(REFERENCE),
        "--predictions", str(prediction_path),
        "--output-dir", str(output_dir)
    ],
    cwd=str(ROOT),
    check=True
)

with open(output_dir / "scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)

print("Weighted F1:", scores["weighted_f1"])
print("SoftCons:", scores["soft_cons"])
print("HardCons:", scores["hard_cons"])
print("Accuracy:", scores["classification"]["accuracy"])
print("Macro F1:", scores["classification"]["macro_f1"])

# ==========================================

gold_df = pd.read_csv(REFERENCE, encoding="utf-8-sig") #correct answer
pred_df = pd.read_csv(prediction_path, encoding="utf-8-sig") #predicted

gold = dict(zip(
    gold_df["instance_id"].astype(str),
    gold_df["label"].astype(str)
))

pred = dict(zip(
    pred_df["instance_id"].astype(str),
    pred_df["label"].astype(str)
))

assert set(gold) == set(pred), "Gold and pred are different！"

ids = list(gold.keys())

y_true = [gold[i] for i in ids]
y_pred = [pred[i] for i in ids]

labels = sorted(set(y_true) | set(y_pred))

display_labels = [
    label.replace("_", "\n")
    for label in labels
]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(9, 7))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=display_labels
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=0,
    colorbar=False,
    text_kw={"fontsize": 24}
)

ax.tick_params(axis="x", labelsize=10)
ax.tick_params(axis="y", labelsize=10)

plt.title("BERT-base Confusion Matrix")
plt.tight_layout()

cm_path = RESULTS_DIR / "confusion_matrix.png"
plt.savefig(cm_path, bbox_inches="tight")
plt.show()

print("\n===== Classification Report =====")

print(classification_report(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0
))

# ==========================================

history_path = RESULTS_DIR / "training_history.csv"

if history_path.exists():

    df = pd.read_csv(history_path)

    for metric in ["loss", "accuracy"]:

        plt.figure(figsize=(8, 5))

        for split in ["train", "val"]:
            col = f"{split}_{metric}"

            if col in df.columns:
                plt.plot(
                    df["epoch"],
                    df[col],
                    marker="o",
                    label=f"{split.title()} {metric.title()}"
                )

        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.title(f"BERT-base {metric.title()} Curve")
        plt.xticks(df["epoch"])
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{metric}_curve.png"
        )
        plt.show()

print("\nAll evaluation outputs saved to:")
print(RESULTS_DIR)
