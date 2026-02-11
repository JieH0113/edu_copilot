"""
主运行脚本 - 完整项目流程
按照 Q1-Q4 的顺序执行所有任务

用法:
    python run_pipeline.py          # 运行完整流程
    python run_pipeline.py --filter-only  # 只运行数据过滤
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_dependencies():
    """检查必需的依赖包是否已安装"""
    required_packages = {
        'sentence_transformers': 'sentence-transformers',
        'sklearn': 'scikit-learn',
        'transformers': 'transformers',
        'datasets': 'datasets',
        'torch': 'torch',
        'tqdm': 'tqdm',
        'dotenv': 'python-dotenv',
        'openai': 'openai',
        'numpy': 'numpy',
        'pandas': 'pandas',
    }
    
    missing_packages = []
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        print("\n⚠️  检测到缺失的依赖包:")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        print("\n请运行以下命令安装依赖:")
        print(f"  pip install {' '.join(missing_packages)}")
        print("\n或安装所有依赖:")
        print("  pip install -r requirements.txt")
        return False
    
    return True

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# 数据路径配置
DATA_GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
DATA_FILTERED_DIR = PROJECT_ROOT / "data" / "filtered"

def print_header(title: str):
    """打印标题"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")

def check_data_file(file_path: Path, min_size: int = 1000) -> bool:
    """检查数据文件是否存在且有效（非空）"""
    if not file_path.exists():
        return False
    
    # 检查文件大小（至少1KB，避免空文件）
    if file_path.stat().st_size < min_size:
        return False
    
    return True

def check_generated_data():
    """检查已生成的数据文件，返回 (sft_exists, pref_exists)"""
    sft_path = DATA_GENERATED_DIR / "sft_5000.jsonl"
    pref_path = DATA_GENERATED_DIR / "pref_5000.jsonl"
    
    sft_exists = check_data_file(sft_path)
    pref_exists = check_data_file(pref_path)
    
    return sft_exists, pref_exists

def check_filtered_data():
    """检查已过滤的数据文件，返回 (sft_exists, pref_exists)"""
    sft_path = DATA_FILTERED_DIR / "sft_3000.jsonl"
    pref_path = DATA_FILTERED_DIR / "pref_3000.jsonl"
    
    sft_exists = check_data_file(sft_path)
    pref_exists = check_data_file(pref_path)
    
    return sft_exists, pref_exists

def count_lines(file_path: Path) -> int:
    """统计文件行数"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except:
        return 0

def run_script(script_name: str, description: str):
    """运行脚本"""
    print_header(description)
    script_path = SCRIPTS_DIR / script_name
    
    if not script_path.exists():
        print(f"❌ 错误: 脚本不存在 {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            check=True
        )
        print(f"\n✅ {description} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} 失败: 返回码 {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ {description} 出错: {e}")
        return False

def run_filter_only():
    """只运行数据过滤步骤"""
    print("\n" + "="*70)
    print("  只运行数据过滤步骤")
    print("="*70)
    
    # 检查生成的数据是否存在
    sft_path = DATA_GENERATED_DIR / "sft_5000.jsonl"
    pref_path = DATA_GENERATED_DIR / "pref_5000.jsonl"
    
    sft_exists = check_data_file(sft_path)
    pref_exists = check_data_file(pref_path)
    
    if not sft_exists and not pref_exists:
        print("\n❌ 错误: 未找到生成的数据文件")
        print(f"  需要文件: {sft_path}")
        print(f"  需要文件: {pref_path}")
        print("\n请先运行数据生成脚本:")
        print("  python scripts/generate_pref.py")
        return
    
    print("\n📁 检测到以下数据文件:")
    if sft_exists:
        sft_count = count_lines(sft_path)
        print(f"  ✓ SFT 数据: {sft_path} ({sft_count} 条)")
    else:
        print(f"  ✗ SFT 数据: {sft_path} (缺失)")
    
    if pref_exists:
        pref_count = count_lines(pref_path)
        print(f"  ✓ Preference 数据: {pref_path} ({pref_count} 条)")
    else:
        print(f"  ✗ Preference 数据: {pref_path} (缺失)")
    
    if not sft_exists or not pref_exists:
        print("\n⚠️  警告: 数据不完整，过滤可能失败")
        response = input("是否继续? (y/n): ")
        if response.lower() != 'y':
            return
    
    # 运行过滤脚本
    print("\n步骤 2/3: 过滤数据")
    if not run_script("filter_data.py", "过滤 SFT 和 Preference 数据"):
        print("❌ 数据过滤失败，请检查错误信息")
        return
    
    print("\n✅ 数据过滤完成!")
    print("\n输出文件位置:")
    print("  - SFT 过滤数据: data/filtered/sft_3000.jsonl")
    print("  - Preference 过滤数据: data/filtered/pref_3000.jsonl")

def main():
    """主流程"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='EduCopilot 项目运行脚本')
    parser.add_argument('--filter-only', action='store_true', 
                        help='只运行数据过滤步骤，跳过数据生成')
    args = parser.parse_args()
    
    # 如果指定了 --filter-only，只运行过滤
    if args.filter_only:
        run_filter_only()
        return
    
    print("\n" + "="*70)
    print("  EduCopilot 项目完整流程")
    print("="*70)
    
    # 检查依赖
    print("\n检查依赖包...")
    if not check_dependencies():
        response = input("\n是否现在安装缺失的依赖? (y/n): ")
        if response.lower() == 'y':
            print("\n正在安装依赖...")
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                    cwd=PROJECT_ROOT,
                    check=True
                )
                print("✅ 依赖安装完成")
                # 重新检查
                if not check_dependencies():
                    print("❌ 仍有依赖缺失，请手动安装")
                    return
            except subprocess.CalledProcessError:
                print("❌ 依赖安装失败，请手动运行: pip install -r requirements.txt")
                return
        else:
            print("❌ 请先安装依赖后再运行")
            return
    
    print("✅ 依赖检查通过")
    
    # 检查环境
    if not os.path.exists(".env"):
        print("\n⚠️  警告: 未找到 .env 文件")
        print("请创建 .env 文件并配置以下变量:")
        print("  - DEEPSEEK_API_KEY")
        print("  - HF_TOKEN (可选，用于下载模型)")
        print("  - BASE_MODEL (可选，默认: Qwen/Qwen2.5-0.5B)")
        print("  - SEED (可选，默认: 42)")
        response = input("\n是否继续? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Q1: 数据生成与过滤
    print("\n" + "="*70)
    print("  Q1: 数据生成与过滤")
    print("="*70)
    
    # 检查已生成的数据
    sft_generated, pref_generated = check_generated_data()
    
    if sft_generated or pref_generated:
        print("\n📁 检测到已有生成的数据文件:")
        if sft_generated:
            sft_path = DATA_GENERATED_DIR / "sft_5000.jsonl"
            sft_count = count_lines(sft_path)
            print(f"  ✓ SFT 数据: {sft_path} ({sft_count} 条)")
        if pref_generated:
            pref_path = DATA_GENERATED_DIR / "pref_5000.jsonl"
            pref_count = count_lines(pref_path)
            print(f"  ✓ Preference 数据: {pref_path} ({pref_count} 条)")
        
        if sft_generated and pref_generated:
            response = input("\n是否使用已有数据，跳过生成步骤? (y/n): ")
            if response.lower() == 'y':
                print("⏭️  跳过数据生成，使用已有数据")
                skip_generation = True
            else:
                print("🔄 将重新生成数据（会覆盖已有文件）")
                skip_generation = False
        else:
            print("\n⚠️  数据不完整，需要生成缺失的数据")
            skip_generation = False
    else:
        print("\n📁 未检测到已生成的数据文件")
        skip_generation = False
    
    # 步骤 1: 生成数据
    if not skip_generation:
        print("\n步骤 1/3: 生成 Preference 数据 (会自动生成 SFT 数据)")
        if not run_script("generate_pref.py", "生成 Preference 和 SFT 数据"):
            print("❌ 数据生成失败，请检查错误信息")
            return
    else:
        print("\n步骤 1/3: 跳过数据生成（使用已有数据）")
    
    # 检查已过滤的数据
    sft_filtered, pref_filtered = check_filtered_data()
    
    if sft_filtered or pref_filtered:
        print("\n📁 检测到已有过滤的数据文件:")
        if sft_filtered:
            sft_path = DATA_FILTERED_DIR / "sft_3000.jsonl"
            sft_count = count_lines(sft_path)
            print(f"  ✓ SFT 数据: {sft_path} ({sft_count} 条)")
        if pref_filtered:
            pref_path = DATA_FILTERED_DIR / "pref_3000.jsonl"
            pref_count = count_lines(pref_path)
            print(f"  ✓ Preference 数据: {pref_path} ({pref_count} 条)")
        
        if sft_filtered and pref_filtered:
            response = input("\n是否使用已有过滤数据，跳过过滤步骤? (y/n): ")
            if response.lower() == 'y':
                print("⏭️  跳过数据过滤，使用已有过滤数据")
                skip_filtering = True
            else:
                print("🔄 将重新过滤数据（会覆盖已有文件）")
                skip_filtering = False
        else:
            print("\n⚠️  过滤数据不完整，需要过滤缺失的数据")
            skip_filtering = False
    else:
        print("\n📁 未检测到已过滤的数据文件")
        skip_filtering = False
    
    # 步骤 2: 过滤数据
    if not skip_filtering:
        print("\n步骤 2/3: 过滤数据")
        if not run_script("filter_data.py", "过滤 SFT 和 Preference 数据"):
            print("❌ 数据过滤失败，请检查错误信息")
            return
    else:
        print("\n步骤 2/3: 跳过数据过滤（使用已有过滤数据）")
    
    # Q2: 模型训练与评估
    print("\n" + "="*70)
    print("  Q2: 模型训练与评估")
    print("="*70)
    
    print("\n步骤 1/3: SFT 训练")
    response = input("是否进行 SFT 训练? (需要 GPU, y/n): ")
    if response.lower() == 'y':
        if not run_script("train_sft.py", "SFT 模型训练"):
            print("⚠️  SFT 训练失败，但可以继续")
    else:
        print("⏭️  跳过 SFT 训练")
    
    print("\n步骤 2/3: DPO 训练")
    response = input("是否进行 DPO 训练? (需要 GPU 和 SFT 模型, y/n): ")
    if response.lower() == 'y':
        if not run_script("train_dpo.py", "DPO 模型训练"):
            print("⚠️  DPO 训练失败，但可以继续")
    else:
        print("⏭️  跳过 DPO 训练")
    
    print("\n步骤 3/3: 模型评估")
    response = input("是否进行模型评估? (需要训练好的模型, y/n): ")
    if response.lower() == 'y':
        if not run_script("evaluate_models.py", "模型评估"):
            print("⚠️  模型评估失败，但可以继续")
    else:
        print("⏭️  跳过模型评估")
    
    # Q3: 多智能体系统
    print("\n" + "="*70)
    print("  Q3: 多智能体教育系统")
    print("="*70)
    
    response = input("是否运行多智能体系统案例研究? (y/n): ")
    if response.lower() == 'y':
        if not run_script("agents_system.py", "多智能体系统案例研究"):
            print("⚠️  多智能体系统运行失败，但可以继续")
    else:
        print("⏭️  跳过多智能体系统")
    
    # Q4: 商业计划
    print("\n" + "="*70)
    print("  Q4: 商业计划与营销")
    print("="*70)
    
    response = input("是否生成商业计划材料? (y/n): ")
    if response.lower() == 'y':
        if not run_script("generate_business_plan.py", "生成商业计划材料"):
            print("⚠️  商业计划生成失败，但可以继续")
    else:
        print("⏭️  跳过商业计划生成")
    
    # 完成
    print("\n" + "="*70)
    print("  ✅ 项目流程执行完成!")
    print("="*70)
    print("\n输出文件位置:")
    print("  - 数据: data/generated/, data/filtered/")
    print("  - 模型: models/sft/, models/dpo/")
    print("  - 评估: outputs/evaluation/")
    print("  - 案例研究: outputs/case_studies/, outputs/sessions/")
    print("  - 商业材料: outputs/business/")
    print("\n")

if __name__ == "__main__":
    main()

