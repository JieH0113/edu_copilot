"""全局配置文件"""
import os
from dataclasses import dataclass
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

@dataclass
class DataConfig:
    """数据生成和过滤配置"""
    TOPICS = [
        "Linear Algebra",
        "Calculus",
        "Probability and Statistics",
        "Data Structures and Algorithms",
        "Machine Learning",
        "Discrete Mathematics",
        "Database Systems",
        "Operating Systems"
    ]
    
    DIFFICULTY_SPECS = {
        "easy": {
            "description": "Single concept, definition-focused, no complex derivations",
            "max_concepts": 1,
            "requires_proof": False
        },
        "medium": {
            "description": "Multiple concepts with worked examples and reasoning",
            "max_concepts": 2,
            "requires_proof": False
        },
        "hard": {
            "description": "Multi-step reasoning, proof required, compare alternatives",
            "max_concepts": 3,
            "requires_proof": True
        }
    }
    
    N_SFT_RAW = 5000
    N_PREF_RAW = 5000
    N_SFT_FILTERED = 3000
    N_PREF_FILTERED = 3000
    
    MIN_OUTPUT_LENGTH = 50
    MAX_OUTPUT_LENGTH = 2048
    EMBEDDING_SIMILARITY_THRESHOLD = 0.95
    MIN_QUALITY_SCORE = 0.6

@dataclass
class ModelConfig:
    """模型训练配置"""
    BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B")
    SFT_MODEL_PATH = os.getenv("SFT_MODEL_PATH", "models/sft")
    DPO_MODEL_PATH = os.getenv("DPO_MODEL_PATH", "models/dpo")
    
    SFT_BATCH_SIZE = 8  # 大幅增加batch size加速训练（根据GPU显存调整：4GB显存用4，8GB用8，16GB+用16）
    SFT_GRAD_ACCUM = 2  # 减少gradient accumulation，有效batch size = 8*2=16
    SFT_EPOCHS = 1  # 减少到1个epoch以加速训练（如果数据质量足够，1个epoch通常足够）
    SFT_LR = 2e-5
    SFT_MAX_LENGTH = 384  # 进一步减少序列长度加速训练（从512减到384）
    
    DPO_BATCH_SIZE = 2  # DPO需要两个模型，显存占用大，8GB显存用2（SFT用8）
    DPO_GRAD_ACCUM = 4  # 增加gradient accumulation保持有效batch size = 2*4=8
    DPO_EPOCHS = 1
    DPO_LR = 1e-5
    DPO_BETA = 0.1
    DPO_MAX_LENGTH = 256  # DPO需要两个模型，进一步减少序列长度节省显存（从384减到256）
    DPO_MAX_PROMPT_LENGTH = 128  # 减少prompt长度（从192减到128）
    
    USE_LORA = True
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05

@dataclass
class APIConfig:
    """API配置"""
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    OPENAI_MODEL = "gpt-4o-mini"
    DEEPSEEK_MODEL = "deepseek-chat"
    
    REQUEST_DELAY = 0.2
    MAX_RETRIES = 3

@dataclass
class EvaluationConfig:
    """评估配置"""
    RUBRIC = {
        "correctness": {"weight": 0.30, "description": "Factual accuracy and correctness"},
        "clarity": {"weight": 0.20, "description": "Clear explanation and logical flow"},
        "completeness": {"weight": 0.20, "description": "How fully the question is addressed"},
        "pedagogical_value": {"weight": 0.15, "description": "Educational effectiveness"},
        "depth": {"weight": 0.10, "description": "Depth of understanding and analysis"},
        "creativity": {"weight": 0.05, "description": "Innovative approaches or insights"}
    }
    
    # 是否使用训练好的 DPO 模型进行评估（True）或使用 API（False）
    # 注意：DPO模型主要用于生成任务，用于评估可能不稳定，建议使用API
    USE_DPO_MODEL_FOR_EVALUATION = False  # 默认使用API，更稳定可靠
    
    TEST_SAMPLES = [
        {"instruction": "Explain the concept of eigenvalues and eigenvectors", "topic": "Linear Algebra", "difficulty": "medium"},
        {"instruction": "Prove that the derivative of e^x is e^x", "topic": "Calculus", "difficulty": "hard"},
        {"instruction": "What is the difference between supervised and unsupervised learning?", "topic": "Machine Learning", "difficulty": "easy"},
        {"instruction": "Implement and explain the quicksort algorithm", "topic": "Data Structures", "difficulty": "medium"},
        {"instruction": "Derive Bayes' theorem from first principles", "topic": "Probability", "difficulty": "hard"}
    ]

# 全局实例
data_config = DataConfig()
model_config = ModelConfig()
api_config = APIConfig()
eval_config = EvaluationConfig()
SEED = int(os.getenv("SEED", "42"))