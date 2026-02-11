"""
Q4: 生成商业计划和营销材料
基于用户提供的代码框架进行完善，整合项目配置与输出逻辑
"""
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
import sys

# 添加父目录到路径以导入 config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import api_config
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

load_dotenv()

# 初始化客户端
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    print("错误: DEEPSEEK_API_KEY未设置，请在.env文件中配置")
    sys.exit(1)

client = OpenAI(
    api_key=api_key, 
    base_url="https://api.deepseek.com"
)

def generate_business_plan() -> str:
    """生成详细商业计划书"""
    prompt = """Create a comprehensive business plan for EduCopilot - an AI educational platform.

PRODUCT: EduCopilot
- Multi-agent LLM system for adaptive learning
- Curriculum-aligned quiz generation
- Real-time evaluation and feedback
- Learning path optimization based on student performance

TARGET: College students and universities

TECHNOLOGY:
- SFT + DPO aligned LLM models (Qwen-2.5-0.5B base)
- Multi-agent orchestration (Quiz, Tutor, Evaluator, Feedback)
- Rubric-guided assessment and filtering logic

Create sections:
1. Executive Summary
2. Problem Statement (Challenges in personalized college education)
3. Solution (Our Multi-agent approach)
4. Market Analysis (EdTech trends)
5. Business Model (Subscription, Institutional licensing)
6. Technology Moat (Custom data synthesis and fine-tuning pipeline)
7. Go-to-Market Strategy
8. Financial Projections (Year 1-3)
9. Team and Funding

Format in markdown."""

    response = client.chat.completions.create(
        model=api_config.DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=3000
    )
    return response.choices[0].message.content

def generate_roadshow() -> str:
    """生成 10 页路演 PPT 大纲"""
    prompt = """Create a 10-slide roadshow presentation outline for EduCopilot to secure funding.

Slides:
1. Title & Vision
2. The Problem: Scaling personalized tutoring in higher education
3. Our Solution: The Multi-agent Educational Copilot
4. Technology: Data synthesis (SFT/DPO) and Agent collaboration
5. Market Opportunity: Global AI in Education
6. Business Model: B2C and B2B SaaS
7. Competitive Advantage: Specialized fine-tuning vs general LLMs
8. Product Roadmap & Traction
9. The Team
10. The Ask: Funding for compute and market expansion

For each slide, provide:
- Key content points
- Visual suggestions
- Speaker notes

Format in markdown."""

    response = client.chat.completions.create(
        model=api_config.DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=2000
    )
    return response.choices[0].message.content

def generate_landing_page() -> str:
    """生成落地页/博客内容"""
    prompt = """Write professional landing page content for EduCopilot.

Target: Tech-savvy college students seeking personalized study help.

Include:
1. Catchy headline
2. Hero section: "Your personal college-level tutor, 24/7"
3. Problem section: Static learning materials vs interactive needs
4. Solution: The power of 4 specialized AI agents working for you
5. Key features: Adaptive Quizzes, Step-by-step Tutoring, Deep Evaluation
6. How it works: Generate -> Learn -> Evaluate -> Feedback
7. Testimonials (Realistic placeholders)
8. Call to Action (CTA)

Format in markdown."""

    response = client.chat.completions.create(
        model=api_config.DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=1500
    )
    return response.choices[0].message.content

def generate_competitor_analysis() -> str:
    """分析主要竞品并展示差异化"""
    prompt = """Analyze competitors for EduCopilot.

Competitors:
1. Coursera (Scaling content)
2. Khan Academy (Guided but non-customized)
3. Chegg (Problem solving focus)
4. New AI Tutoring startups

For each:
- Strengths & Weaknesses
- Market position
- Why EduCopilot wins: (Multi-agent feedback loop, DPO-aligned pedagogical tone)

Create a comparison table in markdown."""

    response = client.chat.completions.create(
        model=api_config.DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_tokens=2000
    )
    return response.choices[0].message.content

def main():
    """生成所有商业材料并保存"""
    print("\n" + "="*60)
    print("正在生成 Q4: 商业计划与营销材料")
    print("="*60 + "\n")
    
    output_dir = "outputs/business"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 商业计划
    print("📝 正在生成商业计划书...")
    plan = generate_business_plan()
    with open(f"{output_dir}/business_plan.md", "w", encoding="utf-8") as f:
        f.write(plan)
    
    # 2. 路演大纲
    print("📊 正在生成路演 PPT 大纲...")
    roadshow = generate_roadshow()
    with open(f"{output_dir}/roadshow_outline.md", "w", encoding="utf-8") as f:
        f.write(roadshow)
    
    # 3. 落地页
    print("✍️  正在生成产品落地页内容...")
    landing = generate_landing_page()
    with open(f"{output_dir}/landing_page.md", "w", encoding="utf-8") as f:
        f.write(landing)
    
    # 4. 竞品分析
    print("🔍 正在生成竞品分析...")
    competitors = generate_competitor_analysis()
    with open(f"{output_dir}/competitor_analysis.md", "w", encoding="utf-8") as f:
        f.write(competitors)
    
    # 5. HTML 落地页展示
    print("🌐 正在创建 HTML 首页预览...")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EduCopilot - AI 教育平台</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; max-width: 900px; margin: 0 auto; padding: 40px; background-color: #f4f7f6; }}
        .card {{ background: white; padding: 50px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        pre {{ white-space: pre-wrap; word-wrap: break-word; background: #fafafa; padding: 20px; border-radius: 8px; border: 1px solid #eee; font-size: 14px; }}
        .header {{ text-align: center; margin-bottom: 30px; }}
        .tagline {{ font-size: 1.2em; color: #7f8c8d; }}
    </style>
</head>
<body>
    <div class="card">
        <div class="header">
            <h1>EduCopilot</h1>
            <p class="tagline">基于多智能体协作的大学生个人教育助理</p>
        </div>
        <div class="content">
            <pre>{landing}</pre>
        </div>
    </div>
</body>
</html>"""

    with open(f"{output_dir}/index.html", "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"\n✅ 所有商业材料已保存至: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()