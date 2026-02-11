"""
Q1.2: 生成5000条SFT数据
方法:Curriculum-Aware Synthesis (课程感知合成)
"""
import os
import json
import random
import time
import re
import signal
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import sys

# 添加父目录到路径以导入config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import data_config, api_config, SEED
except ImportError:
    print("错误: 无法导入config.py,请确保config.py在项目根目录")
    sys.exit(1)

load_dotenv()
random.seed(SEED)

# 检查API key


API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY:
    print("错误: DEEPSEEK_API_KEY未设置,请在.env文件中配置")
    sys.exit(1)
client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com"
)

TARGET_MODEL = "deepseek-chat"

def generate_curriculum_prompt(topic: str, difficulty: str) -> str:
    """生成课程感知的提示词"""
    spec = data_config.DIFFICULTY_SPECS[difficulty]
    
    prompt = f"""You are an expert educational content creator for college-level courses.

Topic: {topic}
Difficulty Level: {difficulty}
Cognitive Load: {spec['description']}

Generate ONE high-quality educational question-answer pair.

REQUIREMENTS:
- Easy: Focus on definitions and basic concepts. No complex derivations.
- Medium: Include worked examples with step-by-step reasoning.
- Hard: Require multi-step reasoning, proofs, or comparing alternatives.

Return ONLY valid JSON (no markdown, no extra text):
{{
  "instruction": "The question or task",
  "input": "",
  "output": "Comprehensive answer with explanations"
}}

CRITICAL JSON FORMATTING RULES:
- All newlines in string values MUST be escaped as \\\\n (double backslash + n)
- All quotes inside strings MUST be escaped as \\\\"
- Do NOT include actual line breaks inside JSON string values
- Keep string values on single lines or properly escape all special characters

Quality criteria:
1. Factually accurate
2. Clear pedagogical structure
3. Appropriate for college students
4. Include examples where needed"""
    
    return prompt

def extract_json_from_text(text: str) -> str:
    """从文本中提取JSON部分"""
    text = text.strip()
    
    # 移除markdown代码块标记
    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()
    
    if text.endswith("```"):
        text = text[:-3].strip()
    
    # 尝试找到JSON对象的开始和结束
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        text = text[start_idx:end_idx + 1]
    
    return text.strip()

def fix_json_string(json_str: str) -> str:
    """修复JSON字符串中的常见问题，特别是未转义的换行符"""
    import re
    
    # 移除控制字符（保留换行符和制表符）
    json_str = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', json_str)
    
    # 使用状态机修复JSON字符串中的换行符
    result = []
    i = 0
    in_string = False
    escape_next = False
    
    while i < len(json_str):
        char = json_str[i]
        
        if escape_next:
            # 转义字符后的字符，直接添加
            result.append(char)
            escape_next = False
        elif char == '\\':
            # 转义字符
            result.append(char)
            escape_next = True
        elif char == '"':
            # 字符串边界
            result.append(char)
            in_string = not in_string
        elif char == '\n' and in_string:
            # 在字符串内的换行符需要转义
            result.append('\\n')
        elif char == '\r':
            # 回车符在JSON字符串中也需要转义
            if in_string:
                result.append('\\r')
            else:
                result.append(char)
        elif char == '\t' and in_string:
            # 制表符在字符串中需要转义
            result.append('\\t')
        else:
            result.append(char)
        
        i += 1
    
    fixed = ''.join(result)
    
    # 如果字符串没有正确闭合，尝试修复（简单处理）
    if in_string:
        # 字符串未闭合，添加闭合引号
        fixed += '"'
    
    return fixed

def generate_one_sample(topic: str, difficulty: str, retry: int = 0) -> dict:
    """生成一条SFT样本"""
    if retry >= api_config.MAX_RETRIES:
        return None
    
    try:
        prompt = generate_curriculum_prompt(topic, difficulty)
        
        # 使用 response_format 强制 JSON 输出（如果模型支持）
        try:
            response = client.chat.completions.create(
                model=TARGET_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1024,
                response_format={"type": "json_object"}  # 强制 JSON 格式
            )
        except Exception:
            # 如果模型不支持 response_format，回退到普通模式
            response = client.chat.completions.create(
                model=TARGET_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1024
            )
        
        content = response.choices[0].message.content.strip()
        
        # 提取和清理 JSON
        content = extract_json_from_text(content)
        
        # 尝试解析 JSON
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # 如果解析失败，尝试修复
            content_fixed = fix_json_string(content)
            try:
                data = json.loads(content_fixed)
            except json.JSONDecodeError:
                # 最后尝试：使用正则表达式提取字段
                try:
                    instruction_match = re.search(r'"instruction"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', content_fixed)
                    output_match = re.search(r'"output"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', content_fixed)
                    
                    if instruction_match and output_match:
                        # 手动构建数据对象
                        data = {
                            "instruction": instruction_match.group(1).replace('\\n', '\n').replace('\\"', '"'),
                            "output": output_match.group(1).replace('\\n', '\n').replace('\\"', '"'),
                            "input": ""
                        }
                    else:
                        raise ValueError("无法提取JSON字段")
                except Exception as e:
                    # 如果还是失败，记录原始内容用于调试
                    if retry == 0:  # 只在第一次尝试时打印详细信息
                        print(f"\nJSON解析失败，原始内容预览: {content[:300]}...")
                    raise ValueError(f"JSON解析失败: {e}")
        
        # 添加元数据
        data["difficulty"] = difficulty
        data["topic"] = topic
        data["method"] = "curriculum_aware_synthesis"
        
        # 验证必需字段
        if not all(k in data for k in ["instruction", "output"]):
            raise ValueError("Missing required fields")
        
        if "input" not in data:
            data["input"] = ""
        
        # 确保 output 是字符串
        if not isinstance(data["output"], str):
            data["output"] = str(data["output"])
        
        # 确保 instruction 是字符串
        if not isinstance(data["instruction"], str):
            data["instruction"] = str(data["instruction"])
        
        return data
        
    except Exception as e:
        if retry < api_config.MAX_RETRIES - 1:
            print(f"\n警告: 生成失败 (尝试 {retry + 1}/{api_config.MAX_RETRIES}): {str(e)[:100]}")
        time.sleep(1)
        return generate_one_sample(topic, difficulty, retry + 1)

# 并发设置
MAX_WORKERS = 30  # 根据API限制调整，30个并发可以在2小时内完成5000个样本

# 线程安全的文件写入锁
write_lock = threading.Lock()

# 全局标志，用于优雅退出
shutdown_flag = threading.Event()

def signal_handler(sig, frame):
    """处理 Ctrl+C 信号"""
    print("\n\n收到中断信号，正在安全退出...")
    print("已生成的数据已保存，可以稍后继续运行。")
    shutdown_flag.set()
    sys.exit(0)

# 注册信号处理器（仅在主线程中）
if threading.current_thread() is threading.main_thread():
    signal.signal(signal.SIGINT, signal_handler)

def main():
    output_path = os.getenv("RAW_SFT_PATH", "data/generated/sft_5000.jsonl")
    n_samples = data_config.N_SFT_RAW
    
    print(f"\n{'='*60}")
    print(f"开始生成SFT数据")
    print(f"{'='*60}")
    print(f"目标数量: {n_samples}")
    print(f"输出路径: {output_path}")
    print(f"使用模型: {TARGET_MODEL}")
    print(f"并发线程数: {MAX_WORKERS}\n")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 平衡难度分布
    difficulty_weights = [0.3, 0.5, 0.2]  # easy, medium, hard
    difficulties = random.choices(
        ["easy", "medium", "hard"],
        weights=difficulty_weights,
        k=n_samples
    )
    
    # 准备任务参数
    tasks = [
        (random.choice(data_config.TOPICS), difficulties[i])
        for i in range(n_samples)
    ]
    
    successful = 0
    failed = 0
    
    # 使用多线程并行生成
    with open(output_path, "w", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交所有任务
            futures = {
                executor.submit(generate_one_sample, topic, difficulty): (topic, difficulty)
                for topic, difficulty in tasks
            }
            
            # 处理完成的任务
            for future in tqdm(as_completed(futures), total=n_samples, desc="生成SFT样本"):
                # 检查是否收到退出信号
                if shutdown_flag.is_set():
                    print("\n正在取消剩余任务...")
                    break
                
                sample = future.result()
                
                if sample:
                    with write_lock:
                        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        f.flush()  # 立即写入，防止数据丢失
                    successful += 1
                else:
                    failed += 1
    
    print(f"\n{'='*60}")
    print(f"✅ SFT数据生成完成")
    print(f"{'='*60}")
    print(f"成功: {successful}")
    print(f"失败: {failed}")
    print(f"输出: {output_path}\n")
    
    # 生成统计信息
    stats = {
        "total": successful,
        "difficulty_distribution": {
            "easy": difficulties.count("easy"),
            "medium": difficulties.count("medium"),
            "hard": difficulties.count("hard")
        },
        "method": "curriculum_aware_synthesis"
    }
    
    stats_path = output_path.replace(".jsonl", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"统计信息: {stats_path}\n")

if __name__ == "__main__":
    main()