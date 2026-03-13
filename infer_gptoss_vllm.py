import json
import logging
import os
import sys
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

# =========================
# Config
# =========================
# 输入为 XLSX，用 diff_uid 从 merged_full.json 取 input 作为推理输入
output_prefix = "rule_infer_03022_orig-gptoss"
DATA_PATH = "data/sft_data_02102026_final.xlsx"  # 含 question, answer, from_load, to_load, owner, diff_uid, qa_pair_id 等列
MERGED_FULL_PATH = "data/merged.json"  # 含 id(=diff_uid), input, output

NUM_RUNS = 5# 运行次数，每次输出到不同的 xlsx
METRICS_PATH = f"results/{output_prefix}_metrics.txt"

MODEL_PATH = "/tmp/mocui/continue-pretrain/sft/gptoss/sft_gptoss120b_checkpoint-83"
# MODEL_PATH = "openai/gpt-oss-120b"
#MODEL_PATH = "/tmp/mocui/continue-pretrain/sft/rule_train/sft_data_02102026_final_noaug"
VLLM_BASE_URL = "http://0.0.0.0:8081/v1"
#VLLM_BASE_URL = "https://mlp.prod.nmlprs.he.k8s.dyn.nesc.nokia.net/nsbtrial/models/open-8x7b/2/v1/"

validate_infer = True

LOG_PATH = f"results/{output_prefix}_infer.log"
os.makedirs("results", exist_ok=True)
log = logging.getLogger("infer")
log.setLevel(logging.DEBUG)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
log.addHandler(_sh)
_fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
_fh.setFormatter(_fmt)
log.addHandler(_fh)

log.info("Args: model=%s  vllm_url=%s  data=%s  merged=%s  num_runs=%d  validate_infer=%s",
         MODEL_PATH, VLLM_BASE_URL, DATA_PATH, MERGED_FULL_PATH, NUM_RUNS, validate_infer)

# =========================
# Load data (XLSX + merged_full.json: diff_uid -> input)
# =========================
# 加载 merged_full.json，按 id 建索引（id 对应 xlsx 的 diff_uid）
with open(MERGED_FULL_PATH, "r", encoding="utf-8") as f:
    merged_list = json.load(f)
merged_by_id = {entry["id"]: entry for entry in merged_list if isinstance(entry, dict) and "id" in entry}

df_input = pd.read_excel(DATA_PATH, engine="openpyxl")
# 将每行转为 dict，NaN 转为空字符串，便于后续使用
def row_to_item(row):
    d = row.to_dict()
    return {k: ("" if pd.isna(v) else str(v).strip() if isinstance(v, str) else v) for k, v in d.items()}

raw_data_all = [row_to_item(df_input.loc[i]) for i in range(len(df_input))]
log.info("Loaded %d samples from XLSX", len(raw_data_all))

# 过滤掉 diff_uid 为空的行
raw_data_all = [item for item in raw_data_all if str(item.get("diff_uid", "")).strip()]
log.info("After filtering empty diff_uid: %d samples", len(raw_data_all))

# 过滤掉 owner 列为 "augmented" 的行
raw_data_all = [item for item in raw_data_all if str(item.get("owner", "")).lower() != "augmented"]
log.info("After filtering owner='augmented': %d samples", len(raw_data_all))

# 按 diff_uid 去重（保留第一次出现的行）
seen_diff_uids = set()
raw_data = []
for item in raw_data_all:
    uid = item.get("diff_uid", "")
    if uid and uid in seen_diff_uids:
        continue
    seen_diff_uids.add(uid)
    raw_data.append(item)
log.info("After dedup by diff_uid: %d samples", len(raw_data))

# 用 diff_uid 从 merged_full.json 取 input；output 仍用 xlsx 的 answer
for item in raw_data:
    diff_uid = item.get("diff_uid", "")
    merged_entry = merged_by_id.get(diff_uid, {})
    item["input"] = merged_entry.get("input", "")
    item["output"] = item.get("answer", "")

raw_data = [item for item in raw_data if item.get("output") != "Maybe"]
log.info("Final %d samples, input from %s by diff_uid", len(raw_data), MERGED_FULL_PATH)

# 保存过滤去重后的原始数据
RAW_EXCEL_PATH = f"results/{output_prefix}_raw.xlsx"
pd.DataFrame(raw_data).to_excel(RAW_EXCEL_PATH, index=False, engine="openpyxl")
log.info("Saved raw data (%d rows) -> %s", len(raw_data), RAW_EXCEL_PATH)

# =========================
# vLLM client
# =========================
client = OpenAI(
    api_key="EMPTY",
    base_url=VLLM_BASE_URL,
)

SYSTEM_PROMPT = (
    "You are a classification model.\n"
    "You must answer strictly with \"Yes\" or \"No\"."
)

DEVELOPER_PROMPT = "Determine whether the following software document change reflects a user-visible behavior change. Answer strictly with \"Yes\" or \"No\"."

def extract_answer(choice) -> dict:
    """
    从 ChatCompletionMessage 中提取 Yes/No 分类答案，
    并返回 reasoning（如果存在）。
    """
    msg = choice.message

    reasoning = ""

    if getattr(msg, "content", None):
        content = msg.content.strip()
    else:
        content = ""
    if getattr(msg, "reasoning", None):
        reasoning = msg.reasoning.strip()
    elif getattr(msg, "reasoning_content", None):
        reasoning = msg.reasoning_content.strip()

    # 仅从 content 里提取分类结果
    if content.startswith("Yes"):
        pred = "Yes"
    elif content.startswith("No"):
        pred = "No"
    else:
        pred = "No"

    return {
        "pred": pred,
        "reasoning": reasoning,
    }

def infer_one(input_text: str) -> str:
    """
    调用 vLLM ChatCompletion API 完成分类推理
    """
    def clean_chatml(text: str) -> str:
        import re
        # 删除所有 <|start|>xxx<|message|> 和 <|end|>
        text = re.sub(r"<\|start\|>.*?<\|message\|>", "", text)
        text = re.sub(r"<\|end\|>", "", text)
        return text.strip()
    try:
        input_text = clean_chatml(input_text)
        word_count = len(input_text.split())
        log.info("Input text word count: %d", word_count)
        #resp = client.chat.completions.create(
        #    model=MODEL_PATH,
        #    messages=[
        #        #{"role": "system", "content": SYSTEM_PROMPT},
        #        {"role": "developer", "content": DEVELOPER_PROMPT},
        #        {"role": "user", "content": input_text},
        #    ],
        #    max_tokens=20480,
        #    temperature=0.0,
        #    top_p=1.0,
        #)
        resp = client.chat.completions.create(
               model=MODEL_PATH,
               messages=[
                   #{"role": "developer", "content": DEVELOPER_PROMPT},
                   {"role": "user",  "content": f"Following is a diff of a product document. Does the change described by the diff contain a software behavior change? Answer strictly with \"Yes\" or \"No\". The document diff:{input_text}"},
               ],
               max_tokens=30*1024,
               temperature=1.0,
               top_p=1.0,
               extra_body={"reasoning_effort": "high"},  # 添加这行
        )

        log.info("chat resp = %s", resp)
        choice = resp.choices[0]
        extracted = extract_answer(choice)
        pred = extracted["pred"]
        reasoning = extracted["reasoning"]
    except Exception as e:
        log.warning("Inference failed for input: %s..., error: %s", input_text[:60], e)
        return {"pred": "No", "reasoning": ""}
    return {"pred": pred, "reasoning": reasoning}

#def infer_completion(input_text: str) -> str:
#    def clean_chatml(text: str) -> str:
#        import re
#        text = re.sub(r"<\|start\|>.*?<\|message\|>", "", text)
#        text = re.sub(r"<\|end\|>", "", text)
#        return text.strip()
#
#    try:
#        input_text = clean_chatml(input_text)
#        word_count = len(input_text.split())
#        print(f"[INFO] Input text word count: {word_count}")
#
#        prompt = (
#            "<|start|>system<|message|>\n"
#            f"{SYSTEM_PROMPT}\n"
#            "<|end|>\n"
#            "<|start|>developer<|message|>\n"
#            f"{DEVELOPER_PROMPT}\n"
#            "<|end|>\n"
#            "<|start|>user<|message|>\n"
#            f"{input_text}\n"
#            "<|end|>\n"
#            "<|start|>assistant<|message|>\n"
#        )
#
#        resp = client.completions.create(
#            model=MODEL_PATH,
#            prompt=prompt,
#            max_tokens=2048,
#            temperature=0.0,
#            top_p=1.0,
#            stop=["<|end|>", "<|start|>"],
#        )
#
#        print(f"completion resp = {resp}")
#        choice = resp.choices[0]
#        pred = choice.text.strip()  # completions API 返回 .text
#
#
#    except Exception as e:
#        print(f"[WARN] Inference failed for input: {input_text[:60]}..., error: {e}")
#        return "No"
#    return pred

def infer_completion(input_text: str) -> str:
    def clean_chatml(text: str) -> str:
        import re
        text = re.sub(r"<\|start\|>.*?<\|message\|>", "", text)
        text = re.sub(r"<\|end\|>", "", text)
        return text.strip()

    try:
        input_text = clean_chatml(input_text)
        word_count = len(input_text.split())
        log.info("Input text word count: %d", word_count)

        prompt = (
            "<|start|>system<|message|>\n"
            f"{SYSTEM_PROMPT}\n"
            "<|end|>\n"
            "<|start|>developer<|message|>\n"
            f"{DEVELOPER_PROMPT}\n"
            "<|end|>\n"
            "<|start|>user<|message|>\n"
            f"{input_text}\n"
            "<|end|>\n"
            "<|start|>assistant<|message|>\n"
        )

        resp = client.completions.create(
            model=MODEL_PATH,
            prompt=prompt,
            max_tokens=2048,
            temperature=0.0,
            top_p=1.0,
            stop=["<|end|>", "<|start|>"],
        )

        log.info("completion resp = %s", resp)
        choice = resp.choices[0]
        pred = choice.text.strip()

    except Exception as e:
        log.warning("Inference failed for input: %s..., error: %s", input_text[:60], e)
        return "No"

    first_word = pred.strip().split()[0] if pred.strip() else ""
    log.info("result is %s", first_word)
    if first_word.lower() == "yes":
        return "Yes"
    elif first_word.lower() == "no":
        return "No"
    else:
        return "No"



# =========================
# Filter data
# =========================


def run_once(run_id, processed_data):
    """单次推理 + 保存 + 评估，返回指标 dict"""
    result_path = f"results/{output_prefix}_run{run_id}.xlsx"
    log.info("\n%s\n  Run %d/%d  ->  %s\n%s", "="*60, run_id, NUM_RUNS, result_path, "="*60)

    results = []
    for idx, item in enumerate(tqdm(processed_data, desc=f"Run {run_id}")):
        if validate_infer and item.get("output") == "Maybe":
            continue

        infer_result = infer_one(item["input"])
        pred = infer_result["pred"]
        log.info("Pred is %s", pred)

        one = dict(item)
        one["assistant"] = pred
        one["reasoning"] = infer_result["reasoning"]
        one["index"] = idx
        results.append(one)

    # Save xlsx
    df_results = pd.DataFrame(results)
    df_results["correct"] = df_results.apply(
        lambda r: r["output"].strip() == r["assistant"].strip(), axis=1
    )
    df_results["correct"] = df_results["correct"].map({True: "Yes", False: "No"})
    df_results.to_excel(result_path, index=False, engine="openpyxl")
    log.info("Saved %d results -> %s", len(results), result_path)

    # Evaluate
    TP = FP = TN = FN = 0
    for item in results:
        gold = item["output"].strip()
        pred = item["assistant"].strip()
        if "\n" in pred:
            pred = pred.splitlines()[-1].strip()
        if gold == "Yes":
            if pred == "Yes":
                TP += 1
            else:
                FN += 1
        else:
            if pred == "No":
                TN += 1
            else:
                FP += 1

    total = TP + TN + FP + FN
    accuracy = (TP + TN) / total if total > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    yes_count = TP + FP
    no_count = TN + FN
    yes_ratio = yes_count / total * 100 if total > 0 else 0
    no_ratio = no_count / total * 100 if total > 0 else 0

    metrics = {
        "run": run_id, "total": total,
        "TP": TP, "FN": FN, "FP": FP, "TN": TN,
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "yes_count": yes_count, "no_count": no_count,
        "yes_ratio": yes_ratio, "no_ratio": no_ratio,
        "result_path": result_path,
    }

    log.info("===== Run %d Evaluation =====", run_id)
    log.info("Total     : %d", total)
    log.info("TP=%d, FN=%d, FP=%d, TN=%d", TP, FN, FP, TN)
    log.info("Pred Yes  : %d/%d (%.2f%%)", yes_count, total, yes_ratio)
    log.info("Pred No   : %d/%d (%.2f%%)", no_count, total, no_ratio)
    log.info("Accuracy  : %.2f%%", accuracy*100)
    log.info("Precision : %.2f%%", precision*100)
    log.info("Recall    : %.2f%%", recall*100)
    log.info("F1-score  : %.2f%%", f1*100)

    return metrics


# =========================
# Multi-run loop
# =========================
all_metrics = []

for run_id in range(1, NUM_RUNS + 1):
    m = run_once(run_id, raw_data)
    all_metrics.append(m)

# =========================
# Write all metrics to a single file
# =========================
n = len(all_metrics)
avg_accuracy = sum(m["accuracy"] for m in all_metrics) / n
avg_precision = sum(m["precision"] for m in all_metrics) / n
avg_recall = sum(m["recall"] for m in all_metrics) / n
avg_f1 = sum(m["f1"] for m in all_metrics) / n
avg_yes_ratio = sum(m["yes_ratio"] for m in all_metrics) / n
avg_no_ratio = sum(m["no_ratio"] for m in all_metrics) / n

with open(METRICS_PATH, "w", encoding="utf-8") as mf:
    mf.write(f"Model: {MODEL_PATH}\n")
    mf.write(f"Data : {DATA_PATH}\n")
    mf.write(f"Runs : {NUM_RUNS}\n")
    mf.write(f"{'='*60}\n\n")
    for m in all_metrics:
        mf.write(f"--- Run {m['run']} ({m['result_path']}) ---\n")
        mf.write(f"  Total     : {m['total']}\n")
        mf.write(f"  TP={m['TP']}, FN={m['FN']}, FP={m['FP']}, TN={m['TN']}\n")
        mf.write(f"  Pred Yes  : {m['yes_count']}/{m['total']} ({m['yes_ratio']:.2f}%)\n")
        mf.write(f"  Pred No   : {m['no_count']}/{m['total']} ({m['no_ratio']:.2f}%)\n")
        mf.write(f"  Accuracy  : {m['accuracy']:.2%}\n")
        mf.write(f"  Precision : {m['precision']:.2%}\n")
        mf.write(f"  Recall    : {m['recall']:.2%}\n")
        mf.write(f"  F1-score  : {m['f1']:.2%}\n\n")
    mf.write(f"{'='*60}\n")
    mf.write(f"Average across {NUM_RUNS} runs:\n")
    mf.write(f"  Pred Yes  : {avg_yes_ratio:.2f}%\n")
    mf.write(f"  Pred No   : {avg_no_ratio:.2f}%\n")
    mf.write(f"  Accuracy  : {avg_accuracy:.2%}\n")
    mf.write(f"  Precision : {avg_precision:.2%}\n")
    mf.write(f"  Recall    : {avg_recall:.2%}\n")
    mf.write(f"  F1-score  : {avg_f1:.2%}\n")

log.info("===== All %d runs complete =====", NUM_RUNS)
log.info("Average Pred Yes  : %.2f%%", avg_yes_ratio)
log.info("Average Pred No   : %.2f%%", avg_no_ratio)
log.info("Average Accuracy  : %.2f%%", avg_accuracy*100)
log.info("Average Precision : %.2f%%", avg_precision*100)
log.info("Average Recall    : %.2f%%", avg_recall*100)
log.info("Average F1-score  : %.2f%%", avg_f1*100)
log.info("Metrics saved -> %s", METRICS_PATH)

