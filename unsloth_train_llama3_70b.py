from unsloth import FastLanguageModel
import torch
max_seq_length = 20480# Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

# 4bit pre quantized models we support for 4x faster downloading + no OOMs.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.3-70B-Instruct", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
    #model_name = "llama33_70b_lora_model", # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
    #model_name = "unsloth/Llama-3.1-Nemotron-70B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
    device_map = "balanced"
)

from unsloth.chat_templates import get_chat_template
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",
)

"""We now add LoRA adapters so we only need to update 1 to 10% of all parameters!

We also add `embed_tokens` and `lm_head` to allow the model to learn out of distribution data.
"""

model.config.use_cache = False
#model.config.dropout = 0.0
#model.config.attention_dropout = 0.0
#if hasattr(model.config, "hidden_dropout_prob"):
#    model.config.hidden_dropout_prob = 0.0

model = FastLanguageModel.get_peft_model(
    model,
    r = 128, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"#,],
                   "embed_tokens","lm_head",], # Add for continual pretraining
    lora_alpha = 32,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = True,   # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

import json
from datasets import Dataset
#fd = open("../qa_for_train_Nokia_TAS_23.11_VNF_BCS_v3-Nokia_TAS_24.7_VNF_BCS_wid.json","r")
fd = open("./data/merged.json","r")
#EOS_TOKEN = tokenizer.eos_token # Must add EOS_TOKEN
data= json.load(fd)

from datasets import Dataset

#def create_llama3_datasets(data):#, train_ratio=0.7, seed=42):
#    """
#    data: list of dicts, each dict has 'input' and 'output'
#    returns: train_dataset, test_dataset (HF Dataset)
#    """
#    train_processed = []
#    for item in data:
#        if item.get("output") == "Maybe":
#            continue
#        text = (
#            "<|begin_of_text|>\n"
#            "<|start_header_id|>user<|end_header_id|>\n"
#            f"Here is a unified diff for software document change, identify if it is a user visual behavior change, answer strictly with 'Yes' or 'No': {item['input']}\n"
#            "<|eot_id|>\n"
#            "<|start_header_id|>assistant<|end_header_id|>\n"
#            f"{item['output']}\n"
#            "<|eot_id|>"
#        )
#        train_processed.append({"text": text})
#
#    train_dataset = Dataset.from_list(train_processed)
#    return train_dataset


def create_llama3_datasets(data, train_ratio=0.7, seed=42):
    """
    Create train and test Hugging Face datasets for Llama 3 fine-tuning.

    Args:
        data (list[dict]): Each dict must have 'input' and 'output' fields.
        train_ratio (float): Ratio of data used for training (default 0.7).
        seed (int): Random seed for reproducibility (default 42).

    Returns:
        train_dataset (Dataset): Training subset.
        test_dataset (Dataset): Testing subset.
    """
    import random
    random.seed(seed)

    # Filter and format data
    processed = []
    for item in data:
        if item.get("output") == "Maybe":
            continue  # Skip uncertain examples
        text = (
            "<|begin_of_text|>\n"
            "<|start_header_id|>user<|end_header_id|>\n"
            f"Here is a unified diff for software document change, identify if it is a user visual behavior change, "
            f"answer strictly with 'Yes' or 'No': {item['input']}\n"
            "<|eot_id|>\n"
            "<|start_header_id|>assistant<|end_header_id|>\n"
            f"{item['output']}\n"
            "<|eot_id|>"
        )
        processed.append({"text": text})

    # Shuffle and split data
    random.shuffle(processed)
    split_idx = int(train_ratio * len(processed))
    train_data = processed[:split_idx]
    test_data = processed[split_idx:]

    # Convert to Hugging Face datasets
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    return train_dataset, test_dataset




train_dataset,_ = create_llama3_datasets(data)

from trl import SFTConfig, SFTTrainer
from transformers import DataCollatorForSeq2Seq
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    data_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer),
    packing = False, # Can make training 5x faster for short sequences.
    args = SFTConfig(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        num_train_epochs = 10,
        save_strategy = "epoch",
        #save_total_limit = 3,
        learning_rate = 5e-5,
        warmup_ratio = 0.0,
        logging_steps = 1,
        optim = "adamw_8bit",
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",
        weight_decay = 0.0,
        max_grad_norm = 1.0,
    )
)


gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

#trainer_stats = trainer.train(resume_from_checkpoint = True)
trainer_stats = trainer.train()
if True:
    model.save_pretrained("llama33_vnfcnf_73split") # Local saving
    tokenizer.save_pretrained("llama33_vnfcnf_73split")
