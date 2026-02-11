"""
工具函数库
提供项目通用的辅助函数
"""
import os
import json
import sys
from pathlib import Path
from typing import List, Dict, Optional

def get_project_root() -> Path:
    """获取项目根目录"""
    # 从 scripts/ 目录向上找到项目根目录
    current = Path(__file__).parent
    if current.name == "scripts":
        return current.parent
    return current

def ensure_dir(path: str):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)

def load_jsonl(file_path: str) -> List[Dict]:
    """加载 JSONL 文件"""
    data = []
    if not os.path.exists(file_path):
        return data
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"警告: 跳过无效的 JSON 行: {e}")
    return data

def save_jsonl(data: List[Dict], file_path: str):
    """保存到 JSONL 文件"""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def load_json(file_path: str) -> Optional[Dict]:
    """加载 JSON 文件"""
    if not os.path.exists(file_path):
        return None
    
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data: Dict, file_path: str, indent: int = 2):
    """保存 JSON 文件"""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def format_prompt(instruction: str, input_text: str = "") -> str:
    """格式化训练提示词"""
    if input_text:
        return f"Instruction: {instruction}\nInput: {input_text}\nResponse:"
    return f"Instruction: {instruction}\nResponse:"

def extract_response(full_text: str) -> str:
    """从完整文本中提取响应部分"""
    if "Response:" in full_text:
        return full_text.split("Response:")[-1].strip()
    return full_text.strip()

def validate_data_sample(sample: Dict, required_keys: List[str]) -> bool:
    """验证数据样本是否包含必需字段"""
    return all(key in sample for key in required_keys)

def print_progress(current: int, total: int, prefix: str = "进度"):
    """打印进度信息"""
    percentage = (current / total * 100) if total > 0 else 0
    print(f"{prefix}: {current}/{total} ({percentage:.1f}%)")

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """安全除法，避免除零错误"""
    if denominator == 0:
        return default
    return numerator / denominator

def truncate_text(text: str, max_length: int = 100) -> str:
    """截断文本到指定长度"""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."

