"""
Q1.3 & Q1.4: 数据过滤
三层过滤策略：硬约束 + 语义多样性 + 质量评分
"""
import os
import json
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import data_config, SEED
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

np.random.seed(SEED)

class DataFilter:
    def __init__(self):
        print("加载embedding模型...")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.filter_log = []
    
    def load_jsonl(self, path: str) -> List[Dict]:
        """加载JSONL文件"""
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    
    def save_jsonl(self, data: List[Dict], path: str):
        """保存到JSONL"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    def log_filter(self, stage: str, before: int, after: int, reason: str):
        """记录过滤日志"""
        removed = before - after
        self.filter_log.append({
            "stage": stage,
            "before": before,
            "after": after,
            "removed": removed,
            "removal_rate": f"{removed/before*100:.2f}%" if before > 0 else "0%",
            "reason": reason
        })
    
    # ========== Layer 1: 硬约束 ==========
    
    def filter_by_length(self, samples: List[Dict], key: str = "output") -> List[Dict]:
        """长度过滤"""
        filtered = []
        for s in samples:
            text = s.get(key, "")
            if data_config.MIN_OUTPUT_LENGTH <= len(text) <= data_config.MAX_OUTPUT_LENGTH:
                filtered.append(s)
        
        self.log_filter(
            "长度过滤",
            len(samples),
            len(filtered),
            f"保留{data_config.MIN_OUTPUT_LENGTH}-{data_config.MAX_OUTPUT_LENGTH}字符"
        )
        return filtered
    
    def filter_by_format(self, samples: List[Dict], required_keys: List[str]) -> List[Dict]:
        """格式验证"""
        filtered = [s for s in samples if all(key in s for key in required_keys)]
        
        self.log_filter(
            "格式验证",
            len(samples),
            len(filtered),
            f"必需字段: {required_keys}"
        )
        return filtered
    
    # ========== Layer 2: 语义多样性 ==========
    
    def deduplicate_exact(self, samples: List[Dict], key: str = "output") -> List[Dict]:
        """精确去重"""
        seen = set()
        filtered = []
        
        for s in samples:
            text = s.get(key, "").strip().lower()
            text_hash = hash(text)
            
            if text_hash not in seen:
                seen.add(text_hash)
                filtered.append(s)
        
        self.log_filter(
            "精确去重",
            len(samples),
            len(filtered),
            "移除完全重复的文本"
        )
        return filtered
    
    def deduplicate_semantic(self, samples: List[Dict], key: str = "output") -> List[Dict]:
        """语义去重（基于embedding）"""
        if len(samples) == 0:
            return samples
        
        print(f"计算{len(samples)}个样本的embeddings...")
        texts = [s.get(key, "") for s in samples]
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # 贪心选择保持多样性
        keep_indices = []
        embeddings_kept = []
        
        for i in tqdm(range(len(samples)), desc="语义去重"):
            if len(keep_indices) == 0:
                keep_indices.append(i)
                embeddings_kept.append(embeddings[i])
            else:
                # 与已保留样本计算相似度
                similarities = cosine_similarity(
                    [embeddings[i]],
                    embeddings_kept
                )[0]
                
                max_sim = np.max(similarities)
                
                if max_sim < data_config.EMBEDDING_SIMILARITY_THRESHOLD:
                    keep_indices.append(i)
                    embeddings_kept.append(embeddings[i])
        
        filtered = [samples[i] for i in keep_indices]
        
        self.log_filter(
            "语义去重",
            len(samples),
            len(filtered),
            f"相似度阈值: {data_config.EMBEDDING_SIMILARITY_THRESHOLD}"
        )
        return filtered
    
    # ========== Layer 3: 质量评分 ==========
    
    def score_by_heuristic(self, sample: Dict) -> float:
        """启发式质量评分"""
        score = 0.0
        output = sample.get("output", "")
        
        # 长度分 (0.3)
        length = len(output)
        if 200 <= length <= 1000:
            score += 0.3
        elif 100 <= length < 200 or 1000 < length <= 1500:
            score += 0.15
        
        # 教育标记 (0.4)
        markers = [
            "example", "for instance", "because", "therefore",
            "first", "second", "finally", "in conclusion",
            "definition", "proof", "theorem", "lemma"
        ]
        marker_count = sum(1 for m in markers if m.lower() in output.lower())
        score += min(marker_count * 0.08, 0.4)
        
        # 结构分 (0.3)
        has_structure = any([
            "\n\n" in output,
            output.count("\n") >= 2,
            ":" in output,
        ])
        if has_structure:
            score += 0.3
        
        return min(score, 1.0)
    
    def filter_by_quality(self, samples: List[Dict], top_k: int = None) -> List[Dict]:
        """质量过滤"""
        print("计算质量分数...")
        
        scored_samples = []
        for s in tqdm(samples, desc="评分"):
            score = self.score_by_heuristic(s)
            if score >= data_config.MIN_QUALITY_SCORE:
                s["quality_score"] = score
                scored_samples.append(s)
        
        scored_samples.sort(key=lambda x: x["quality_score"], reverse=True)
        
        if top_k:
            filtered = scored_samples[:top_k]
        else:
            filtered = scored_samples
        
        self.log_filter(
            "质量过滤",
            len(samples),
            len(filtered),
            f"最低分数: {data_config.MIN_QUALITY_SCORE}, Top-{top_k if top_k else 'all'}"
        )
        return filtered
    
    # ========== 完整流程 ==========
    
    def filter_sft_data(self, input_path: str, output_path: str, target_size: int):
        """SFT数据过滤流程"""
        print(f"\n{'='*60}")
        print(f"过滤SFT数据: {input_path}")
        print(f"{'='*60}\n")
        
        samples = self.load_jsonl(input_path)
        print(f"原始样本数: {len(samples)}\n")
        
        # Layer 1
        samples = self.filter_by_format(samples, ["instruction", "output"])
        samples = self.filter_by_length(samples, key="output")
        
        # Layer 2
        samples = self.deduplicate_exact(samples, key="output")
        samples = self.deduplicate_semantic(samples, key="output")
        
        # Layer 3
        samples = self.filter_by_quality(samples, top_k=target_size)
        
        self.save_jsonl(samples, output_path)
        print(f"\n✅ 过滤完成: {output_path}")
        print(f"   最终数量: {len(samples)}\n")
        
        return samples
    
    def filter_preference_data(self, input_path: str, output_path: str, target_size: int):
        """Preference数据过滤流程"""
        print(f"\n{'='*60}")
        print(f"过滤Preference数据: {input_path}")
        print(f"{'='*60}\n")
        
        samples = self.load_jsonl(input_path)
        print(f"原始样本数: {len(samples)}\n")
        
        # Layer 1
        samples = self.filter_by_format(samples, ["prompt", "chosen", "rejected"])
        samples = self.filter_by_length(samples, key="chosen")
        
        # Layer 2
        samples = self.deduplicate_exact(samples, key="prompt")
        samples = self.deduplicate_semantic(samples, key="prompt")
        
        # Layer 3: 使用winner_metadata的分数
        if samples and "winner_metadata" in samples[0]:
            for s in samples:
                s["quality_score"] = s.get("winner_metadata", {}).get("total_score", 0.5)
            
            samples.sort(key=lambda x: x["quality_score"], reverse=True)
            samples = samples[:target_size]
            
            self.log_filter(
                "质量过滤",
                len(samples),
                min(len(samples), target_size),
                f"基于rubric分数选择Top-{target_size}"
            )
        else:
            if len(samples) > target_size:
                samples = list(np.random.choice(samples, target_size, replace=False))
                self.log_filter("随机采样", len(samples), target_size, "无质量分数")
        
        self.save_jsonl(samples, output_path)
        print(f"\n✅ 过滤完成: {output_path}")
        print(f"   最终数量: {len(samples)}\n")
        
        return samples
    
    def print_summary(self):
        """打印过滤摘要"""
        print(f"\n{'='*60}")
        print("过滤摘要")
        print(f"{'='*60}\n")
        
        for log in self.filter_log:
            print(f"阶段: {log['stage']}")
            print(f"  之前: {log['before']}")
            print(f"  之后: {log['after']}")
            print(f"  移除: {log['removed']} ({log['removal_rate']})")
            print(f"  原因: {log['reason']}\n")
    
    def save_summary(self, output_path: str):
        """保存摘要"""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.filter_log, f, indent=2, ensure_ascii=False)
        print(f"摘要已保存: {output_path}")

def main():
    filter_system = DataFilter()
    
    # 过滤SFT数据
    sft_input = os.getenv("RAW_SFT_PATH", "data/generated/sft_5000.jsonl")
    sft_output = os.getenv("FILTERED_SFT_PATH", "data/filtered/sft_3000.jsonl")
    
    if os.path.exists(sft_input):
        filter_system.filter_sft_data(sft_input, sft_output, data_config.N_SFT_FILTERED)
    else:
        print(f"⚠️  SFT数据文件不存在: {sft_input}")
    
    # 过滤Preference数据
    pref_input = os.getenv("RAW_PREF_PATH", "data/generated/pref_5000.jsonl")
    pref_output = os.getenv("FILTERED_PREF_PATH", "data/filtered/pref_3000.jsonl")
    
    if os.path.exists(pref_input):
        filter_system.filter_preference_data(pref_input, pref_output, data_config.N_PREF_FILTERED)
    else:
        print(f"⚠️  Preference数据文件不存在: {pref_input}")
    
    # 打印和保存摘要
    filter_system.print_summary()
    filter_system.save_summary("data/filtered/filter_summary.json")

if __name__ == "__main__":
    main()