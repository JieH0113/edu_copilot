#!/usr/bin/env python3
"""
验证项目输出文件完整性
检查所有模块的输出是否符合要求
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple

def count_jsonl_lines(file_path: str) -> int:
    """统计JSONL文件的行数"""
    if not os.path.exists(file_path):
        return 0
    with open(file_path, 'r', encoding='utf-8') as f:
        return sum(1 for line in f if line.strip())

def verify_q1_data() -> Dict[str, any]:
    """验证 Q1: 数据合成与过滤"""
    print("=" * 60)
    print("验证 Q1: 数据合成与过滤")
    print("=" * 60)
    
    results = {
        "sft_generated": False,
        "pref_generated": False,
        "sft_filtered": False,
        "pref_filtered": False,
        "sft_generated_count": 0,
        "pref_generated_count": 0,
        "sft_filtered_count": 0,
        "pref_filtered_count": 0,
        "filter_summary": None
    }
    
    # 检查原始生成数据
    sft_generated_path = "data/generated/sft_5000.jsonl"
    pref_generated_path = "data/generated/pref_5000.jsonl"
    
    if os.path.exists(sft_generated_path):
        count = count_jsonl_lines(sft_generated_path)
        results["sft_generated_count"] = count
        results["sft_generated"] = count >= 5000
        print(f"[OK] SFT 原始数据: {count} 条 ({'符合要求' if count >= 5000 else '不足5000条'})")
    else:
        print(f"[ERROR] SFT 原始数据文件不存在: {sft_generated_path}")
    
    if os.path.exists(pref_generated_path):
        count = count_jsonl_lines(pref_generated_path)
        results["pref_generated_count"] = count
        results["pref_generated"] = count >= 5000
        print(f"[OK] Preference 原始数据: {count} 条 ({'符合要求' if count >= 5000 else '不足5000条'})")
    else:
        print(f"[ERROR] Preference 原始数据文件不存在: {pref_generated_path}")
    
    # 检查过滤后数据
    sft_filtered_path = "data/filtered/sft_3000.jsonl"
    pref_filtered_path = "data/filtered/pref_3000.jsonl"
    
    if os.path.exists(sft_filtered_path):
        count = count_jsonl_lines(sft_filtered_path)
        results["sft_filtered_count"] = count
        results["sft_filtered"] = count >= 3000
        print(f"[OK] SFT 过滤数据: {count} 条 ({'符合要求' if count >= 3000 else '不足3000条'})")
    else:
        print(f"[ERROR] SFT 过滤数据文件不存在: {sft_filtered_path}")
    
    if os.path.exists(pref_filtered_path):
        count = count_jsonl_lines(pref_filtered_path)
        results["pref_filtered_count"] = count
        results["pref_filtered"] = count >= 3000
        print(f"[OK] Preference 过滤数据: {count} 条 ({'符合要求' if count >= 3000 else '不足3000条'})")
    else:
        print(f"[ERROR] Preference 过滤数据文件不存在: {pref_filtered_path}")
    
    # 检查过滤摘要
    filter_summary_path = "data/filtered/filter_summary.json"
    if os.path.exists(filter_summary_path):
        with open(filter_summary_path, 'r', encoding='utf-8') as f:
            summary_data = json.load(f)
        results["filter_summary"] = summary_data
        print(f"[OK] 过滤摘要文件存在")
        if isinstance(summary_data, list) and len(summary_data) > 0:
            # 解析列表格式的摘要
            sft_stages = [s for s in summary_data if 'sft' in str(s).lower() or 'instruction' in str(s)]
            pref_stages = [s for s in summary_data if 'pref' in str(s).lower() or 'prompt' in str(s)]
            
            if sft_stages:
                first_sft = sft_stages[0].get('before', 'N/A')
                last_sft = [s for s in summary_data if '质量过滤' in s.get('stage', '') or 'quality' in s.get('stage', '').lower()]
                if last_sft:
                    final_sft = last_sft[-1].get('after', 'N/A')
                    print(f"  SFT过滤: {first_sft} → {final_sft}")
            
            if pref_stages:
                first_pref = pref_stages[0].get('before', 'N/A')
                last_pref = [s for s in summary_data if '质量过滤' in s.get('stage', '') or 'quality' in s.get('stage', '').lower()]
                if last_pref:
                    final_pref = last_pref[-1].get('after', 'N/A')
                    print(f"  Preference过滤: {first_pref} → {final_pref}")
    else:
        print(f"[WARNING] 过滤摘要文件不存在: {filter_summary_path}")
    
    # 验证过滤比例
    if results["sft_generated_count"] > 0 and results["sft_filtered_count"] > 0:
        ratio = results["sft_filtered_count"] / results["sft_generated_count"]
        print(f"  SFT 过滤率: {ratio:.2%} (保留 {results['sft_filtered_count']}/{results['sft_generated_count']})")
    
    if results["pref_generated_count"] > 0 and results["pref_filtered_count"] > 0:
        ratio = results["pref_filtered_count"] / results["pref_generated_count"]
        print(f"  Preference 过滤率: {ratio:.2%} (保留 {results['pref_filtered_count']}/{results['pref_generated_count']})")
    
    print()
    return results

def verify_q2_models() -> Dict[str, any]:
    """验证 Q2: 模型训练与评估"""
    print("=" * 60)
    print("验证 Q2: 模型训练与评估")
    print("=" * 60)
    
    results = {
        "sft_model_exists": False,
        "dpo_model_exists": False,
        "evaluation_exists": False,
        "evaluation_summary": None
    }
    
    # 检查 SFT 模型
    sft_model_path = "models/sft/adapter_model.safetensors"
    if os.path.exists(sft_model_path):
        size = os.path.getsize(sft_model_path) / (1024 * 1024)  # MB
        results["sft_model_exists"] = True
        print(f"[OK] SFT 模型存在: {sft_model_path} ({size:.2f} MB)")
    else:
        print(f"[ERROR] SFT 模型不存在: {sft_model_path}")
    
    # 检查 DPO 模型
    dpo_model_path = "models/dpo/adapter_model.safetensors"
    if os.path.exists(dpo_model_path):
        size = os.path.getsize(dpo_model_path) / (1024 * 1024)  # MB
        results["dpo_model_exists"] = True
        print(f"[OK] DPO 模型存在: {dpo_model_path} ({size:.2f} MB)")
    else:
        print(f"[ERROR] DPO 模型不存在: {dpo_model_path}")
    
    # 检查评估结果
    evaluation_summary_path = "outputs/evaluation/evaluation_summary.md"
    evaluation_results_path = "outputs/evaluation/evaluation_results.json"
    
    if os.path.exists(evaluation_summary_path):
        results["evaluation_exists"] = True
        print(f"[OK] 评估摘要存在: {evaluation_summary_path}")
        
        # 读取并解析评估摘要
        with open(evaluation_summary_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # 提取评估结果
        if "平均" in content:
            print("  [OK] 包含平均分数统计")
        if "获胜统计" in content:
            print("  [OK] 包含获胜统计")
            
        results["evaluation_summary"] = content[:500]  # 保存前500字符用于检查
    
    if os.path.exists(evaluation_results_path):
        with open(evaluation_results_path, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)
        print(f"[OK] 评估结果JSON存在: {evaluation_results_path}")
        
        # 检查评估结果的合理性
        if isinstance(eval_data, list) and len(eval_data) > 0:
            print(f"  [OK] 包含 {len(eval_data)} 个测试案例")
            
            # 检查分数范围
            all_scores = []
            for item in eval_data:
                if 'scores' in item:
                    scores = item['scores']
                    for model in ['base', 'sft', 'dpo']:
                        if model in scores and scores[model] is not None:
                            all_scores.append(scores[model])
            
            if all_scores:
                min_score = min(all_scores)
                max_score = max(all_scores)
                avg_score = sum(all_scores) / len(all_scores)
                print(f"  [OK] 分数范围: {min_score:.1f} - {max_score:.1f}, 平均: {avg_score:.1f}")
                
                # 检查分数是否在合理范围内 (0-100)
                if all(0 <= s <= 100 for s in all_scores):
                    print(f"  [PASS] 所有分数在合理范围内 (0-100)")
                else:
                    print(f"  [WARNING] 存在超出范围 (0-100) 的分数")
        else:
            print(f"  [WARNING] 评估结果为空或格式不正确")
    else:
        print(f"[WARNING] 评估结果JSON不存在: {evaluation_results_path}")
    
    print()
    return results

def verify_q3_agents() -> Dict[str, any]:
    """验证 Q3: 多智能体教育系统"""
    print("=" * 60)
    print("验证 Q3: 多智能体教育系统")
    print("=" * 60)
    
    results = {
        "case_study_report_exists": False,
        "session_history_exists": False,
        "case_count": 0,
        "agent_count": 0,
        "has_evaluations": False
    }
    
    # 检查案例研究报告
    case_study_paths = [
        "outputs/case_studies/case_study_report_1.md",
        "outputs/case_studies/case_study_report.md"
    ]
    
    for path in case_study_paths:
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024  # KB
            results["case_study_report_exists"] = True
            print(f"[OK] 案例研究报告存在: {path} ({size:.2f} KB)")
            
            # 检查报告内容
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 检查关键内容
            required_sections = ["案例", "评估结果", "总分", "各维度得分"]
            found_sections = [s for s in required_sections if s in content]
            print(f"  [OK] 包含关键章节: {', '.join(found_sections)}")
            break
    
    # 检查会话记录
    session_path = "outputs/sessions/case_studies.json"
    if os.path.exists(session_path):
        results["session_history_exists"] = True
        with open(session_path, 'r', encoding='utf-8') as f:
            sessions = json.load(f)
        
        if isinstance(sessions, list):
            results["case_count"] = len(sessions)
            print(f"[OK] 会话记录存在: {session_path}")
            print(f"  [OK] 包含 {len(sessions)} 个案例")
            
            # 检查每个案例的完整性
            required_fields = ["case_number", "question", "explanation", "student_answer", "evaluation", "feedback"]
            complete_cases = 0
            
            for session in sessions:
                has_all_fields = all(field in session for field in required_fields)
                if has_all_fields:
                    complete_cases += 1
                
                # 检查评估字段
                if "evaluation" in session and isinstance(session["evaluation"], dict):
                    if "score" in session["evaluation"]:
                        results["has_evaluations"] = True
            
            print(f"  [OK] 完整案例: {complete_cases}/{len(sessions)}")
            
            # 检查Agent使用情况
            agents_used = set()
            for session in sessions:
                if "agents_used" in session and isinstance(session["agents_used"], list):
                    agents_used.update(session["agents_used"])
            
            results["agent_count"] = len(agents_used)
            print(f"  [OK] 使用的Agent: {', '.join(sorted(agents_used))}")
            
            # 检查答案质量分布
            quality_dist = {}
            for session in sessions:
                quality = session.get("answer_quality", "unknown")
                quality_dist[quality] = quality_dist.get(quality, 0) + 1
            
            if quality_dist:
                print(f"  [OK] 答案质量分布:")
                for quality, count in sorted(quality_dist.items()):
                    quality_map = {
                        'excellent': '优秀',
                        'good': '良好',
                        'medium': '中等',
                        'poor': '较差',
                        'off_topic': '答非所问'
                    }
                    quality_cn = quality_map.get(quality, quality)
                    print(f"    - {quality_cn} ({quality}): {count} 个")
        else:
            print(f"  [WARNING] 会话记录格式不正确（应为列表）")
    else:
        print(f"[ERROR] 会话记录不存在: {session_path}")
    
    print()
    return results

def verify_q4_business() -> Dict[str, any]:
    """验证 Q4: 商业计划与营销"""
    print("=" * 60)
    print("验证 Q4: 商业计划与营销")
    print("=" * 60)
    
    results = {
        "business_plan_exists": False,
        "roadshow_exists": False,
        "competitor_analysis_exists": False,
        "landing_page_exists": False
    }
    
    required_files = {
        "商业计划书": ("business_plan", "outputs/business/business_plan.md"),
        "路演大纲": ("roadshow", "outputs/business/roadshow_outline.md"),
        "竞品分析": ("competitor_analysis", "outputs/business/competitor_analysis.md"),
        "落地页": ("landing_page", "outputs/business/landing_page.md")
    }
    
    for name, (key, path) in required_files.items():
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024  # KB
            results[f"{key}_exists"] = True
            print(f"[OK] {name}存在: {path} ({size:.2f} KB)")
            
            # 检查文件内容长度
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                line_count = len(content.split('\n'))
                word_count = len(content.split())
                print(f"  [OK] 内容: {line_count} 行, {word_count} 字")
        else:
            print(f"[ERROR] {name}不存在: {path}")
    
    print()
    return results

def generate_summary(q1_results: Dict, q2_results: Dict, q3_results: Dict, q4_results: Dict):
    """生成验证摘要"""
    print("=" * 60)
    print("验证摘要")
    print("=" * 60)
    
    all_passed = True
    
    # Q1 验证
    q1_passed = (
        q1_results["sft_generated"] and 
        q1_results["pref_generated"] and 
        q1_results["sft_filtered"] and 
        q1_results["pref_filtered"]
    )
    status = "[PASS]" if q1_passed else "[FAIL]"
    print(f"Q1: 数据合成与过滤 - {status}")
    if not q1_passed:
        all_passed = False
    
    # Q2 验证
    q2_passed = (
        q2_results["sft_model_exists"] and 
        q2_results["dpo_model_exists"] and 
        q2_results["evaluation_exists"]
    )
    status = "[PASS]" if q2_passed else "[FAIL]"
    print(f"Q2: 模型训练与评估 - {status}")
    if not q2_passed:
        all_passed = False
    
    # Q3 验证
    q3_passed = (
        q3_results["case_study_report_exists"] and 
        q3_results["session_history_exists"] and 
        q3_results["case_count"] > 0 and
        q3_results["has_evaluations"]
    )
    status = "[PASS]" if q3_passed else "[FAIL]"
    print(f"Q3: 多智能体教育系统 - {status}")
    if not q3_passed:
        all_passed = False
    
    # Q4 验证
    q4_passed = (
        q4_results["business_plan_exists"] and 
        q4_results["roadshow_exists"] and 
        q4_results["competitor_analysis_exists"] and 
        q4_results["landing_page_exists"]
    )
    status = "[PASS]" if q4_passed else "[FAIL]"
    print(f"Q4: 商业计划与营销 - {status}")
    if not q4_passed:
        all_passed = False
    
    print()
    if all_passed:
        print("[SUCCESS] 所有模块验证通过！项目输出完整。")
    else:
        print("[WARNING] 部分模块验证未通过，请检查上述输出。")
    
    return all_passed

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("项目输出文件完整性验证")
    print("=" * 60 + "\n")
    
    # 确保在项目根目录运行
    if not os.path.exists("config.py"):
        print("[ERROR] 错误: 请在项目根目录运行此脚本")
        return
    
    # 执行验证
    q1_results = verify_q1_data()
    q2_results = verify_q2_models()
    q3_results = verify_q3_agents()
    q4_results = verify_q4_business()
    
    # 生成摘要
    all_passed = generate_summary(q1_results, q2_results, q3_results, q4_results)
    
    # 返回退出码
    return 0 if all_passed else 1

if __name__ == "__main__":
    exit(main())

