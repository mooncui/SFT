import torch
from transformers import TextStreamer
from unsloth import FastLanguageModel
import random

# Define parameters
max_seq_length = 20*1024# Choose any! We auto support RoPE Scaling internally!
dtype = None  # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True  # Use 4bit quantization to reduce memory usage. Can be False.
DEBUG = False 
if not DEBUG:

    # Load the model and tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        #model_name = "unsloth/Llama-3.3-70B-Instruct", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
        #model_name = "llama33_full_nomaybe", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
        model_name = "llama33_vnfcnf_73split", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
        #model_name = "outputs/checkpoint-15176", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )
    
    FastLanguageModel.for_inference(model)


import json
from datasets import Dataset
#fd = open("train.json","r")
#fd = open("../qa_for_train_Nokia_TAS_23.11_VNF_BCS_v3-Nokia_TAS_24.7_VNF_BCS_wid.json","r")
fd = open("data/merged.json","r")
validate_infer = True 

data= json.load(fd)
#def create_llama3_datasets(data, train_ratio=0.7, seed=42):
#    """
#    data: list of dicts, each dict has 'input' and 'output'
#    returns: train_dataset, test_dataset (HF Dataset)
#    """
#    test_processed = []
#    for index,item in enumerate(data):
#        if item.get("output") == "Maybe":
#            continue 
#        text = (
#            "<|begin_of_text|>\n"
#            "<|start_header_id|>user<|end_header_id|>\n"
#            f"Here is a unified diff for software document change, identify if it is a user visual behavior change, answer strictly with 'Yes' or 'No': {item['input']}\n"
#            "<|eot_id|>\n"
#        )
#        test_processed.append({"text": text,"index":index})
#
#    test_dataset = Dataset.from_list(test_processed)
#    return test_dataset
#
#test_dataset = create_llama3_datasets(data)
def create_llama3_datasets(data, train_ratio=0.7, seed=42):
    """
    Create train and test Hugging Face datasets for Llama 3 inference or evaluation.

    Args:
        data (list[dict]): Each dict must have 'input' and 'output' fields.
        train_ratio (float): Ratio of data used for training (default 0.7).
        seed (int): Random seed for reproducibility (default 42).

    Returns:
        train_dataset (Dataset): Training subset.
        test_dataset (Dataset): Testing subset.
    """
    random.seed(seed)

    processed = []
    for index, item in enumerate(data):
        if item.get("output") == "Maybe":
            continue  # Skip uncertain examples
        text = (
            "<|begin_of_text|>\n"
            "<|start_header_id|>user<|end_header_id|>\n"
            f"Here is a unified diff for software document change, identify if it is a user visual behavior change, "
            f"answer strictly with 'Yes' or 'No': {item['input']}\n"
            "<|eot_id|>\n"
        )
        processed.append({"text": text, "index": index})

    # Shuffle and split into train/test sets
    random.shuffle(processed)
    split_idx = int(train_ratio * len(processed))
    train_data = processed[:split_idx]
    test_data = processed[split_idx:]

    # Convert to Hugging Face datasets
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    return train_dataset, test_dataset
_,test_dataset = create_llama3_datasets(data)
print(f"number are:{len(data)}, {len(test_dataset)}")

results = []
if not DEBUG:
    #for index,item in enumerate(test_dataset.select(range(min(50, len(test_dataset))))):
    for index,item in enumerate(test_dataset):
        print(f"{index}/{len(test_dataset)}")
        prompt = item["text"]
        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate the response
        #text_streamer = TextStreamer(tokenizer)
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False
            #temperature=0.0
        )
        
        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_length:]
        new_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        print("\n=== New text ===")
        print(new_text)
        results.append({"user":prompt,"input":data[item["index"]]["input"],"output":data[item["index"]]["output"],"assistant":new_text,"id":data[item["index"]]["id"]})
    
    with open("results/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

import json
with open("results/results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

TP = FP = TN = FN = 0
faults = []

for item in data:
    gold = item["output"].strip()
    pred = item["assistant"].strip()

    if "\n" in pred:
        pred = pred.splitlines()[-1].strip()

    if gold == "Yes":
        if pred == "Yes":
            TP += 1
        else:
            FN += 1
            faults.append(item)
    else:  # gold == "No"
        if pred == "No":
            TN += 1
        else:
            FP += 1
            faults.append(item)

accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP+TN+FP+FN) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"Total: {TP+TN+FP+FN}")
print(f"TP={TP}, FN={FN}, FP={FP}, TN={TN}")
print(f"Accuracy : {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall   : {recall:.2%}")
print(f"F1-score : {f1:.2%}")
with open("results/faults.json", "w", encoding="utf-8") as f:
    json.dump(faults, f, ensure_ascii=False, indent=2)
