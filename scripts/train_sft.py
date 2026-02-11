"""
Q2.1: SFT训练
使用LoRA在Qwen-2.5-0.5B上进行监督微调
"""
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import model_config, SEED
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

def load_model_and_tokenizer(model_name: str):
    """加载模型和tokenizer，应用LoRA"""
    print(f"加载模型: {model_name}")
    
    # 检查GPU可用性
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ 检测到 GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        device = "cpu"
        print("⚠️  警告: 未检测到 GPU，将使用 CPU 训练（速度会很慢）")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 根据GPU可用性选择加载方式
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"  # 自动分配到GPU
        )
    else:
        # CPU模式：不使用device_map，手动移动到CPU
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32  # CPU使用float32
        )
        model = model.to(device)
    
    # ==================== FIX START ====================
    # 关键修改：开启输入层的梯度需求
    # 这在使用 Gradient Checkpointing + LoRA 时是必须的
    model.enable_input_require_grads()
    
    # 关闭 cache，因为 gradient checkpointing 与 use_cache 不兼容
    model.config.use_cache = False
    # ==================== FIX END ======================

    # 应用LoRA
    if model_config.USE_LORA:
        print("应用LoRA配置...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=model_config.LORA_R,
            lora_alpha=model_config.LORA_ALPHA,
            lora_dropout=model_config.LORA_DROPOUT,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none"
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    return model, tokenizer

def preprocess_function(examples, tokenizer, max_length=512):
    """
    格式化数据: Instruction + Response
    只在Response部分计算loss
    使用更简单可靠的方法
    """
    input_ids_list = []
    labels_list = []
    
    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        input_text = examples.get("input", [""] * len(examples["instruction"]))[i]
        output = examples["output"][i]
        
        # 构建prompt和response文本
        if input_text:
            prompt_text = f"Instruction: {instruction}\nInput: {input_text}\nResponse:"
        else:
            prompt_text = f"Instruction: {instruction}\nResponse:"
        
        # Tokenize prompt
        prompt_encoded = tokenizer(
            prompt_text,
            add_special_tokens=True,
            return_tensors=None
        )
        prompt_ids = prompt_encoded["input_ids"]
        
        # Tokenize response
        response_encoded = tokenizer(
            output,
            add_special_tokens=False,
            return_tensors=None
        )
        response_ids = response_encoded["input_ids"]
        
        # 合并并添加EOS
        combined_ids = prompt_ids + response_ids + [tokenizer.eos_token_id]
        
        # 记录原始prompt长度（用于创建labels）
        original_prompt_len = len(prompt_ids)
        
        # 截断到max_length
        if len(combined_ids) > max_length:
            # 优先保留prompt，截断response
            available_len = max_length - original_prompt_len - 1  # -1 for eos
            if available_len > 0:
                combined_ids = prompt_ids + response_ids[:available_len] + [tokenizer.eos_token_id]
            else:
                # 如果prompt本身就超过max_length，截断prompt
                combined_ids = prompt_ids[:max_length-1] + [tokenizer.eos_token_id]
                original_prompt_len = len(combined_ids) - 1  # 更新prompt长度
        
        # 创建labels：prompt部分为-100，response部分为实际token
        # 使用实际的prompt长度（可能因截断而改变）
        actual_prompt_len = min(original_prompt_len, len(combined_ids) - 1)
        label = [-100] * actual_prompt_len + combined_ids[actual_prompt_len:]
        
        # 确保label长度与input_ids完全一致
        if len(label) != len(combined_ids):
            if len(label) < len(combined_ids):
                label += [-100] * (len(combined_ids) - len(label))
            else:
                label = label[:len(combined_ids)]
        
        # 统一padding到max_length
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        
        if len(combined_ids) < max_length:
            # Padding
            padding_len = max_length - len(combined_ids)
            combined_ids = combined_ids + [pad_token_id] * padding_len
            label = label + [-100] * padding_len  # padding部分不计算loss
        elif len(combined_ids) > max_length:
            combined_ids = combined_ids[:max_length]
            label = label[:max_length]
        
        input_ids_list.append(combined_ids)
        labels_list.append(label)
    
    return {
        "input_ids": input_ids_list,
        "labels": labels_list
    }

def train_sft(data_path: str, output_dir: str, base_model: str = None):
    """主训练函数"""
    
    if base_model is None:
        base_model = model_config.BASE_MODEL
    
    print(f"\n{'='*60}")
    print("开始SFT训练")
    print(f"{'='*60}")
    print(f"基础模型: {base_model}")
    print(f"训练数据: {data_path}")
    print(f"输出目录: {output_dir}\n")
    
    # 检查数据文件
    if not os.path.exists(data_path):
        print(f"❌ 错误: 数据文件不存在: {data_path}")
        print("请先运行 filter_data.py 生成训练数据")
        return
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer(base_model)
    
    # 加载数据
    print(f"加载训练数据...")
    dataset = load_dataset("json", data_files=data_path, split="train")
    print(f"样本数: {len(dataset)}")
    
    # 预处理（优化速度）
    print("预处理数据...")
    dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, model_config.SFT_MAX_LENGTH),
        batched=True,
        batch_size=200,  # 增加批处理大小加速预处理
        remove_columns=dataset.column_names,
        desc="Tokenizing",
        num_proc=2 if torch.cuda.is_available() else 1  # 多进程预处理（如果有GPU）
    )
    
    # 验证数据格式
    print("验证数据格式...")
    sample = dataset[0]
    print(f"  样本input_ids长度: {len(sample['input_ids'])}")
    print(f"  样本labels长度: {len(sample['labels'])}")
    
    # 检查GPU并设置训练参数
    use_fp16 = torch.cuda.is_available()
    dataloader_pin_memory = torch.cuda.is_available()
    
    effective_batch_size = model_config.SFT_BATCH_SIZE * model_config.SFT_GRAD_ACCUM
    total_steps = (len(dataset) + effective_batch_size - 1) // effective_batch_size * model_config.SFT_EPOCHS
    
    print(f"\n训练配置:")
    print(f"  设备: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    print(f"  Batch Size: {model_config.SFT_BATCH_SIZE}")
    print(f"  Gradient Accumulation: {model_config.SFT_GRAD_ACCUM}")
    print(f"  有效 Batch Size: {effective_batch_size}")
    print(f"  总样本数: {len(dataset)}")
    print(f"  每轮步数: {(len(dataset) + effective_batch_size - 1) // effective_batch_size}")
    print(f"  总步数: {total_steps}")
    print(f"  最大序列长度: {model_config.SFT_MAX_LENGTH}")
    
    # 训练参数（优化速度）
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=model_config.SFT_BATCH_SIZE,
        gradient_accumulation_steps=model_config.SFT_GRAD_ACCUM,
        num_train_epochs=model_config.SFT_EPOCHS,
        learning_rate=model_config.SFT_LR,
        fp16=use_fp16,
        bf16=False,
        dataloader_pin_memory=dataloader_pin_memory,
        dataloader_num_workers=4 if torch.cuda.is_available() else 0,  # 多进程加载数据
        dataloader_prefetch_factor=2 if torch.cuda.is_available() else None,  # 预取数据
        logging_steps=5,  # 减少日志频率
        save_strategy="epoch",
        save_total_limit=1,  # 只保留最新模型
        report_to="none",
        seed=SEED,
        warmup_ratio=0.05,  # 减少warmup比例（从0.1减到0.05）
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        optim="adamw_torch",
        gradient_checkpointing=True,  # 保持开启以节省显存
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=None
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator
    )
    
    print("\n🚀 开始训练...\n")
    trainer.train()
    
    print(f"\n💾 保存模型到 {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("\n✅ SFT训练完成!")

def main():
    data_path = os.getenv("FILTERED_SFT_PATH", "data/filtered/sft_3000.jsonl")
    output_dir = model_config.SFT_MODEL_PATH
    
    train_sft(data_path, output_dir)

if __name__ == "__main__":
    main()