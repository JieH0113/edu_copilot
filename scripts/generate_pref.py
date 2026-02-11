"""
Q1.2: 生成5000条Preference数据
方法：Rubric-Guided Preference Synthesis (规则引导偏好合成)
"""
import os
import json
import random
import time
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import sys
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import data_config, api_config, eval_config, SEED
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

load_dotenv()
random.seed(SEED)

API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY:
    print("错误: DEEPSEEK_API_KEY未设置,请在.env文件中配置")
    sys.exit(1)
client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com"
)

TARGET_MODEL = "deepseek-chat"


# 指令模板
INSTRUCTION_TEMPLATES = [
    "Explain the concept of {concept} in {topic}",
    "What is {concept} and why is it important in {topic}?",
    "Describe {concept} with a concrete example",
    "Compare and contrast {concept} with related concepts",
    "Derive or prove the key properties of {concept}",
]

CONCEPT_SEEDS = {
    "Linear Algebra": ["eigenvalues", "matrix decomposition", "vector spaces"],
    "Calculus": ["derivatives", "integrals", "limits", "continuity"],
    "Probability and Statistics": ["Bayes theorem", "expectation", "variance"],
    "Data Structures and Algorithms": ["sorting", "binary trees", "graph traversal"],
    "Machine Learning": ["gradient descent", "overfitting", "regularization"],
}

def generate_instruction(topic: str) -> str:
    """生成多样化指令"""
    template = random.choice(INSTRUCTION_TEMPLATES)
    concepts = CONCEPT_SEEDS.get(topic, ["key concept"])
    concept = random.choice(concepts)
    return template.format(concept=concept, topic=topic)

def generate_response_pair(instruction: str, topic: str) -> tuple:
    """生成两个不同策略的回答"""
    responses = []
    
    for temp, style in [(0.2, "concise and precise"), (0.9, "detailed and engaging")]:
        prompt = f"""You are an educational assistant. Answer this question in a {style} manner.

Question: {instruction}
Topic: {topic}

Provide a clear educational response for college students."""
        
        try:
            response = client.chat.completions.create(
                model=TARGET_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_tokens=512
            )
            
            responses.append({
                "text": response.choices[0].message.content,
                "temperature": temp,
                "style": style
            })
            
        except Exception as e:
            print(f"\n警告: 生成回答失败: {e}")
            return None, None
    
    return responses[0], responses[1]

def evaluate_response(instruction: str, response: str) -> dict:
    """使用rubric评估回答质量"""
    prompt = f"""Evaluate this educational response using the rubric:

QUESTION: {instruction}
RESPONSE: {response}

RUBRIC:
1. Correctness (0-2): Factual accuracy
2. Clarity (0-2): Clear explanation and organization
3. Pedagogical Value (0-2): Educational effectiveness

Return ONLY valid JSON:
{{
  "correctness": <0-2>,
  "clarity": <0-2>,
  "pedagogical_value": <0-2>,
  "reasoning": "brief explanation"
}}"""
    
    try:
        response = client.chat.completions.create(
            model=TARGET_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=256
        )
        
        content = response.choices[0].message.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
        if content.endswith("```"):
            content = content.rsplit("\n", 1)[0]
        
        scores = json.loads(content.strip())
        
        # 计算总分
        weights = eval_config.RUBRIC
        total = (
            scores["correctness"] * weights["correctness"]["weight"] +
            scores["clarity"] * weights["clarity"]["weight"] +
            scores["pedagogical_value"] * weights["pedagogical_value"]["weight"]
        ) / 2.0
        
        scores["total_score"] = total
        return scores
        
    except Exception as e:
        # 如果评估失败，返回中性分数
        return {
            "correctness": 1,
            "clarity": 1,
            "pedagogical_value": 1,
            "total_score": 0.5,
            "reasoning": f"Evaluation failed: {e}"
        }

def generate_preference_sample(topic: str, retry: int = 0) -> dict:
    """生成一个preference样本"""
    if retry >= api_config.MAX_RETRIES:
        return None
    
    try:
        instruction = generate_instruction(topic)
        resp_a, resp_b = generate_response_pair(instruction, topic)
        
        if not resp_a or not resp_b:
            raise ValueError("Failed to generate responses")
        
        # 评估两个回答
        score_a = evaluate_response(instruction, resp_a["text"])
        score_b = evaluate_response(instruction, resp_b["text"])
        
        # 基于分数确定winner
        winner = 0 if score_a["total_score"] >= score_b["total_score"] else 1
        
        sample = {
            "prompt": instruction,
            "chosen": resp_a["text"] if winner == 0 else resp_b["text"],
            "rejected": resp_b["text"] if winner == 0 else resp_a["text"],
            "topic": topic,
            "winner_metadata": score_a if winner == 0 else score_b,
            "loser_metadata": score_b if winner == 0 else score_a,
            "method": "rubric_guided_synthesis"
        }
        
        return sample
        
    except Exception as e:
        print(f"\n警告: 生成失败 (尝试 {retry + 1}): {e}")
        time.sleep(1)
        return generate_preference_sample(topic, retry + 1)

# 并发设置 - Preference生成需要更多API调用，使用更多并发
MAX_WORKERS = 40  # 每个样本需要4个API调用，40个并发可以在2小时内完成5000个样本

# 线程安全的文件写入锁
write_lock = threading.Lock()

def main():
    output_path = os.getenv("RAW_PREF_PATH", "data/generated/pref_5000.jsonl")
    n_samples = data_config.N_PREF_RAW
    
    print(f"\n{'='*60}")
    print(f"开始生成Preference数据")
    print(f"{'='*60}")
    print(f"目标数量: {n_samples}")
    print(f"输出路径: {output_path}")
    print(f"并发线程数: {MAX_WORKERS}\n")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    successful = 0
    failed = 0
    
    # 准备任务参数
    tasks = [random.choice(data_config.TOPICS) for _ in range(n_samples)]
    
    # 使用多线程并行生成
    with open(output_path, "w", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交所有任务
            futures = {
                executor.submit(generate_preference_sample, topic): topic
                for topic in tasks
            }
            
            # 处理完成的任务
            for future in tqdm(as_completed(futures), total=n_samples, desc="生成Preference样本"):
                sample = future.result()
                
                if sample:
                    with write_lock:
                        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        f.flush()  # 立即写入，防止数据丢失
                    successful += 1
                else:
                    failed += 1
    
    print(f"\n{'='*60}")
    print(f"✅ Preference数据生成完成")
    print(f"{'='*60}")
    print(f"成功: {successful}")
    print(f"失败: {failed}")
    print(f"输出: {output_path}\n")
    
    # 自动运行 generate_sft.py
    print(f"\n{'='*60}")
    print(f"开始自动运行 SFT 数据生成...")
    print(f"{'='*60}\n")
    
    try:
        # 获取当前脚本所在目录和项目根目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)  # scripts 的父目录就是项目根目录
        sft_script = os.path.join(script_dir, "generate_sft.py")
        
        # 确保脚本存在
        if not os.path.exists(sft_script):
            raise FileNotFoundError(f"找不到脚本: {sft_script}")
        
        # 使用 subprocess 运行 generate_sft.py
        # 在项目根目录运行，确保能正确导入 config.py
        result = subprocess.run(
            [sys.executable, sft_script],
            check=True,
            cwd=project_root
        )
        
        print(f"\n{'='*60}")
        print(f"✅ 所有数据生成任务完成！")
        print(f"{'='*60}\n")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 运行 generate_sft.py 时出错: {e}")
        print(f"返回码: {e.returncode}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"\n❌ 文件未找到: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 未知错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()