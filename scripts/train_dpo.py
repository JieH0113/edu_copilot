"""
Q2.1: DPO 训练 - Windows 兼容稳定性增强版
修复了 GradScaler 导致的 AssertionError 错误
"""
import os
import torch
import json
import sys
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    set_seed
)
from trl import DPOTrainer, DPOConfig
from peft import PeftModel, LoraConfig

# 加入项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import model_config, SEED
except ImportError:
    print("错误: 无法导入 config.py")
    sys.exit(1)

set_seed(SEED)

def load_sft_model_for_dpo(sft_model_path: str):
    """加载 SFT 模型（保持 PEFT 结构，不进行合并以增强稳定性）"""
    print(f"正在加载模型: {sft_model_path}")
    
    # 基础模型名称
    base_model_name = model_config.BASE_MODEL
    
    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        sft_model_path if os.path.exists(os.path.join(sft_model_path, "tokenizer_config.json")) else base_model_name,
        trust_remote_code=True,
        padding_side="right" # DPO 必须使用右填充
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. 以 float16 加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )
    
    # 同步 tokenizer 的 pad_token 到模型配置，避免警告
    if model.config.pad_token_id is None or model.config.pad_token_id != tokenizer.pad_token_id:
        model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model.config, 'bos_token_id') and model.config.bos_token_id != tokenizer.bos_token_id:
        model.config.bos_token_id = tokenizer.bos_token_id

    # 2. 加载 SFT 适配器
    adapter_path = os.path.join(sft_model_path, "adapter_config.json")
    if os.path.exists(adapter_path):
        print("检测到 LoRA 适配器，正在加载...")
        model = PeftModel.from_pretrained(model, sft_model_path, is_trainable=True)
        # 确保 PeftModel 的基础模型配置也同步
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'config'):
            if model.base_model.config.pad_token_id != tokenizer.pad_token_id:
                model.base_model.config.pad_token_id = tokenizer.pad_token_id
    else:
        print("未检测到适配器，正在为基础模型添加 LoRA 配置...")
        peft_config = LoraConfig(
            r=model_config.LORA_R,
            lora_alpha=model_config.LORA_ALPHA,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=model_config.LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = PeftModel(model, peft_config)

    # [关键修复] 显式确保参数需要梯度，并启用训练模式
    model.train()
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32) # 提高稳定性
    
    # 启用输入梯度（修复 Windows 下 gradient_checkpointing 的问题）
    if torch.cuda.is_available():
        model.enable_input_require_grads()

    return model, tokenizer

def train_dpo():
    data_path = os.getenv("FILTERED_PREF_PATH", "data/filtered/pref_3000.jsonl")
    sft_model_path = model_config.SFT_MODEL_PATH
    output_dir = model_config.DPO_MODEL_PATH
    
    print(f"\n🚀 启动 DPO 训练流程")
    
    # 检查数据
    if not os.path.exists(data_path):
        print(f"❌ 数据不存在: {data_path}")
        return

    # 加载模型
    model, tokenizer = load_sft_model_for_dpo(sft_model_path)
    
    # 加载数据
    dataset = load_dataset("json", data_files=data_path, split="train")
    print(f"✅ 数据加载完成，样本数: {len(dataset)}")

    # 训练配置
    dpo_config = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=model_config.DPO_BATCH_SIZE,
        gradient_accumulation_steps=model_config.DPO_GRAD_ACCUM,
        num_train_epochs=model_config.DPO_EPOCHS,
        learning_rate=model_config.DPO_LR,
        beta=model_config.DPO_BETA,
        max_length=model_config.DPO_MAX_LENGTH,
        max_prompt_length=model_config.DPO_MAX_PROMPT_LENGTH,
        
        # [核心优化] 针对 Windows 报错的调整
        # 如果依然报错，请将 fp16 设为 False。因为 Qwen-0.5B 很小，fp32 也能跑。
        fp16=torch.cuda.is_available(), 
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        
        logging_steps=5,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
        seed=SEED
    )

     # DPO Trainer
     # 注意：ref_model 设为 None。TRL 会自动关闭 LoRA 适配器来作为参考模型。
     # 注意：新版本的 TRL 中，tokenizer 会自动从模型配置加载，不需要单独传递
    trainer = DPOTrainer(
         model=model,
         ref_model=None, 
         args=dpo_config,
         train_dataset=dataset
     )

    print("\n🔥 开始训练步...")
    trainer.train()

    print(f"\n💾 保存 LoRA 适配器到 {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✅ DPO 训练完成!")

if __name__ == "__main__":
    train_dpo()