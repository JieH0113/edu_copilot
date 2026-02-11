"""
Q2.2: 模型评估
使用DeepSeek-V3作为LLM Judge评估三个模型
"""
import os
import json
import torch
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from openai import OpenAI
import sys

#sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

try:
    from config import model_config, api_config, eval_config
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

class ModelEvaluator:
    def __init__(self):
        self.deepseek_client = OpenAI(
            api_key=api_config.DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com"
        )
        self.models = {}
        self.tokenizers = {}
    
    def load_model(self, model_name: str, model_path: str):
        """加载模型（支持 LoRA）"""
        print(f"加载 {model_name}: {model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 检查是否是 LoRA 模型
        if os.path.exists(os.path.join(model_path, "adapter_config.json")):
            # 加载基础模型
            base_model_name = model_config.BASE_MODEL
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            # 加载 LoRA 权重
            model = PeftModel.from_pretrained(base_model, model_path)
            print(f"  使用 LoRA 适配器")
        else:
            # 普通模型
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        
        self.models[model_name] = model
        self.tokenizers[model_name] = tokenizer
        
        print(f"✓ {model_name} 加载完成")
    
    def generate_response(self, model_name: str, instruction: str, max_new_tokens: int = 512) -> str:
        """生成回答"""
        model = self.models[model_name]
        tokenizer = self.tokenizers[model_name]
        
        prompt = f"Instruction: {instruction}\nResponse:"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id
            )
        
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "Response:" in full_response:
            response = full_response.split("Response:")[-1].strip()
        else:
            response = full_response.strip()
        
        return response
    
    def judge_with_deepseek(self, instruction: str, responses: Dict[str, str]) -> Dict:
        """使用DeepSeek-V3评判"""
        judge_prompt = f"""You are an expert educational evaluator. Evaluate the following responses.

QUESTION:
{instruction}

"""
        
        for model_name, response in responses.items():
            judge_prompt += f"\n{model_name.upper()} RESPONSE:\n{response}\n"
        
        judge_prompt += f"""
EVALUATION CRITERIA:
1. Correctness (40%): Factual accuracy and completeness
2. Clarity (30%): Clear explanation and logical flow
3. Pedagogical Value (30%): Educational effectiveness

Provide:
1. Score for each response (0-10)
2. Ranking (1st, 2nd, 3rd)
3. Brief reasoning

Respond in JSON format:
{{
  "evaluations": {{
    "base": {{"score": X, "rank": Y, "reasoning": "..."}},
    "sft": {{"score": X, "rank": Y, "reasoning": "..."}},
    "dpo": {{"score": X, "rank": Y, "reasoning": "..."}}
  }},
  "overall_winner": "model_name",
  "summary": "Brief comparison"
}}"""
        
        try:
            response = self.deepseek_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.1,
                max_tokens=1024
            )
            
            content = response.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content.rsplit("\n", 1)[0]
            
            result = json.loads(content.strip())
            return result
            
        except Exception as e:
            print(f"评判错误: {e}")
            return {
                "evaluations": {name: {"score": 5, "rank": 1, "reasoning": "Error"} for name in responses},
                "overall_winner": "unknown",
                "summary": f"Evaluation failed: {e}"
            }
    
    def evaluate_all_models(self, test_samples: List[Dict]) -> List[Dict]:
        """评估所有模型"""
        results = []
        
        for idx, sample in enumerate(test_samples):
            print(f"\n{'='*60}")
            print(f"测试案例 {idx + 1}/{len(test_samples)}")
            print(f"{'='*60}")
            print(f"问题: {sample['instruction']}")
            print()
            
            responses = {}
            for model_name in self.models.keys():
                print(f"生成 {model_name} 的回答...")
                response = self.generate_response(model_name, sample['instruction'])
                responses[model_name] = response
                print(f"✓ {model_name}: {len(response)} 字符")
            
            print("\n使用 DeepSeek-V3 评判...")
            judgment = self.judge_with_deepseek(sample['instruction'], responses)
            
            result = {
                "test_case": idx + 1,
                "instruction": sample['instruction'],
                "topic": sample.get('topic', 'N/A'),
                "difficulty": sample.get('difficulty', 'N/A'),
                "responses": responses,
                "judgment": judgment
            }
            
            results.append(result)
            
            print("\n📊 评判结果:")
            for model_name, eval_data in judgment.get('evaluations', {}).items():
                print(f"  {model_name.upper()}: 分数={eval_data.get('score', 0)}, 排名={eval_data.get('rank', 'N/A')}")
            print(f"  胜者: {judgment.get('overall_winner', 'N/A')}")
        
        return results
    
    def save_results(self, results: List[Dict], output_path: str):
        """保存结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 结果已保存: {output_path}")
    
    def generate_summary_table(self, results: List[Dict]) -> str:
        """生成摘要表格"""
        table = "# 模型评估摘要\n\n"
        table += "| 测试案例 | 主题 | 难度 | Base分数 | SFT分数 | DPO分数 | 胜者 |\n"
        table += "|---------|------|------|---------|---------|---------|------|\n"
        
        total_scores = {"base": 0, "sft": 0, "dpo": 0}
        total_wins = {"base": 0, "sft": 0, "dpo": 0}
        
        for result in results:
            case = result['test_case']
            topic = result['topic']
            difficulty = result['difficulty']
            
            evals = result['judgment'].get('evaluations', {})
            base_score = evals.get('base', {}).get('score', 0)
            sft_score = evals.get('sft', {}).get('score', 0)
            dpo_score = evals.get('dpo', {}).get('score', 0)
            winner = result['judgment'].get('overall_winner', 'N/A')
            
            table += f"| {case} | {topic} | {difficulty} | {base_score} | {sft_score} | {dpo_score} | {winner} |\n"
            
            total_scores['base'] += base_score
            total_scores['sft'] += sft_score
            total_scores['dpo'] += dpo_score
            
            if winner in total_wins:
                total_wins[winner] += 1
        
        n = len(results)
        table += f"| **平均** | - | - | {total_scores['base']/n:.2f} | {total_scores['sft']/n:.2f} | {total_scores['dpo']/n:.2f} | - |\n"
        
        table += f"\n## 获胜统计\n\n"
        table += f"- Base模型: {total_wins['base']} 次\n"
        table += f"- SFT模型: {total_wins['sft']} 次\n"
        table += f"- DPO模型: {total_wins['dpo']} 次\n"
        
        return table

def main():
    print("\n" + "="*60)
    print("模型评估 - LLM-as-a-Judge")
    print("="*60 + "\n")
    
    evaluator = ModelEvaluator()
    
    # 加载模型
    print("加载模型...")
    evaluator.load_model("base", model_config.BASE_MODEL)
    
    if os.path.exists(model_config.SFT_MODEL_PATH):
        evaluator.load_model("sft", model_config.SFT_MODEL_PATH)
    else:
        print(f"⚠️  SFT模型未找到: {model_config.SFT_MODEL_PATH}")
    
    if os.path.exists(model_config.DPO_MODEL_PATH):
        evaluator.load_model("dpo", model_config.DPO_MODEL_PATH)
    else:
        print(f"⚠️  DPO模型未找到: {model_config.DPO_MODEL_PATH}")
    
    print()
    
    # 评估
    test_samples = eval_config.TEST_SAMPLES
    results = evaluator.evaluate_all_models(test_samples)
    
    # 保存结果
    output_dir = "outputs/evaluation"
    evaluator.save_results(results, f"{output_dir}/evaluation_results.json")
    
    # 生成摘要
    summary = evaluator.generate_summary_table(results)
    with open(f"{output_dir}/evaluation_summary.md", "w", encoding="utf-8") as f:
        f.write(summary)
    
    print(f"\n✅ 评估摘要已保存: {output_dir}/evaluation_summary.md")
    print("\n" + summary)

if __name__ == "__main__":
    main()