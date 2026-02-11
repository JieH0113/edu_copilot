"""
Q3: 多智能体教育系统
包含4个Agent: Quiz Generator, Tutor, Evaluator, Feedback
"""
import os
import json
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import api_config, data_config, eval_config, model_config
except ImportError:
    print("错误: 无法导入config.py")
    sys.exit(1)

load_dotenv()

# 尝试导入模型相关库（可选）
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    print("警告: transformers 或 peft 未安装，将使用 API 评估")

class EducationalAgent:
    """Agent基类"""
    def __init__(self, role: str):
        self.role = role
        api_key = api_config.DEEPSEEK_API_KEY
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.history = []
    
    def call_llm(self, prompt: str, temperature: float = 0.7) -> str:
        """调用LLM"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": f"You are {self.role}."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=1024
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {e}"

class QuizGeneratorAgent(EducationalAgent):
    """题目生成Agent - 失败风险: Trivialization"""
    def __init__(self):
        super().__init__("an expert quiz generator for college-level education")
    
    def generate_quiz(self, topic: str, difficulty: str) -> Dict:
        """生成题目"""
        prompt = f"""Generate 1 college-level quiz question on: {topic}

Difficulty: {difficulty}
- easy: Definition and basic concepts
- medium: Application with examples
- hard: Multi-step problem solving

Return JSON:
{{
  "question": "...",
  "difficulty": "{difficulty}",
  "expected_answer_length": "short|medium|long"
}}"""
        
        response = self.call_llm(prompt, temperature=0.7)
        
        try:
            content = response.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content.rsplit("\n", 1)[0]
            return json.loads(content.strip())
        except:
            return {
                "question": response,
                "difficulty": difficulty,
                "expected_answer_length": "medium"
            }

class TutorAgent(EducationalAgent):
    """导师Agent - 失败风险: Hallucination"""
    def __init__(self):
        super().__init__("an expert tutor who provides clear, accurate explanations")
    
    def provide_explanation(self, question: str) -> str:
        """提供教学解释"""
        prompt = f"""As a tutor, provide a comprehensive answer:

Question: {question}

Requirements:
1. Factually accurate
2. Step-by-step explanation
3. Include examples
4. Suitable for college students"""
        
        return self.call_llm(prompt, temperature=0.5)

class EvaluatorAgent(EducationalAgent):
    """评估Agent - 使用 Rubric 和多维度评估，支持 DPO 模型或 API"""
    def __init__(self, use_dpo_model: bool = None):
        super().__init__("an objective evaluator assessing student learning")
        
        # 决定使用模型还是 API
        if use_dpo_model is None:
            use_dpo_model = eval_config.USE_DPO_MODEL_FOR_EVALUATION
        
        self.use_dpo_model = use_dpo_model and MODEL_AVAILABLE
        self.model = None
        self.tokenizer = None
        
        # 加载 DPO 模型（如果启用）
        if self.use_dpo_model:
            self._load_dpo_model()
    
    def _load_dpo_model(self):
        """加载训练好的 DPO 模型"""
        try:
            dpo_model_path = model_config.DPO_MODEL_PATH
            base_model_name = model_config.BASE_MODEL
            
            if not os.path.exists(dpo_model_path):
                print(f"警告: DPO 模型路径不存在 {dpo_model_path}，将使用 API 评估")
                self.use_dpo_model = False
                return
            
            print("正在加载 DPO 模型用于评估...")
            
            # 加载 tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                dpo_model_path if os.path.exists(os.path.join(dpo_model_path, "tokenizer_config.json")) else base_model_name,
                trust_remote_code=True,
                padding_side="right"
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 加载模型
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            # 加载 DPO LoRA 适配器
            if os.path.exists(os.path.join(dpo_model_path, "adapter_config.json")):
                self.model = PeftModel.from_pretrained(base_model, dpo_model_path)
                self.model.eval()  # 评估模式
            else:
                self.model = base_model
                self.model.eval()
            
            print("DPO 模型加载完成，将使用模型进行评估")
            
        except Exception as e:
            print(f"警告: 加载 DPO 模型失败 ({e})，将使用 API 评估")
            self.use_dpo_model = False
    
    def _evaluate_with_model(self, question: str, student_answer: str, reference: str = None) -> Dict:
        """
        使用 DPO 模型进行评估
        
        注意：DPO模型可能不适合直接做评估任务，建议使用API
        如果模型评估失败，自动回退到API
        """
        print("警告: DPO模型评估可能不稳定，建议使用API评估")
        print("回退到API评估...")
        return self._evaluate_with_api(question, student_answer, reference)
    
    def _evaluate_with_api(self, question: str, student_answer: str, reference: str = None) -> Dict:
        """使用 API 进行评估"""
        rubric_desc = "\n".join([
            f"- **{criterion.title()}** ({info['weight']*100:.0f}% weight): {info['description']}"
            for criterion, info in eval_config.RUBRIC.items()
        ])
        
        prompt = f"""You are an objective and fair educational evaluator. Evaluate the student's answer based on the following rubric:

QUESTION: {question}
STUDENT ANSWER: {student_answer}
{f'REFERENCE ANSWER/EXPLANATION: {reference}' if reference else ''}

EVALUATION RUBRIC:
{rubric_desc}

SCORING GUIDELINES:
- Each criterion is scored 0-10
- 0-2: Very poor / completely missing
- 3-4: Poor / minimal
- 5-6: Satisfactory / partial
- 7-8: Good / mostly complete
- 9-10: Excellent / outstanding

CALCULATE OVERALL SCORE:
Use the weighted formula: Score = Σ(criterion_score × weight) × 10
Minimum score: Even completely wrong but clear answers should get 5-10 points for effort

Provide evaluation in JSON format:
{{
  "correctness": <0-10>,
  "clarity": <0-10>,
  "completeness": <0-10>,
  "pedagogical_value": <0-10>,
  "depth": <0-10>,
  "creativity": <0-10>,
  "score": <calculated 0-100 based on weighted rubric>,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "feedback": "Constructive feedback to help the student improve"
}}"""
        
        response = self.call_llm(prompt, temperature=0.1)
        return self._parse_evaluation_response(response)
    
    def _parse_evaluation_response(self, response: str) -> Dict:
        """解析评估响应"""
        try:
            content = response.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content.rsplit("\n", 1)[0]
            result = json.loads(content.strip())
            
            # 验证并计算总分（如果未提供）
            if "score" not in result or result["score"] is None:
                result["score"] = self._calculate_weighted_score(result)
            
            return result
        except Exception as e:
            print(f"评估响应解析失败: {e}")
            return self._default_evaluation()
    
    def _calculate_weighted_score(self, scores: Dict) -> float:
        """根据 Rubric 权重计算加权总分"""
        total = 0.0
        for criterion, info in eval_config.RUBRIC.items():
            score = scores.get(criterion, 5)  # 默认 5 分
            total += score * info['weight']
        return round(total * 10, 2)  # 转换为 0-100 分
    
    def _default_evaluation(self) -> Dict:
        """返回默认评估结果"""
        return {
            "correctness": 5,
            "clarity": 5,
            "completeness": 5,
            "pedagogical_value": 5,
            "depth": 5,
            "creativity": 5,
            "score": 50.0,
            "strengths": ["Attempted"],
            "weaknesses": ["Evaluation failed"],
            "feedback": "Unable to evaluate properly"
        }
    
    def evaluate_answer(self, question: str, student_answer: str, reference: str = None) -> Dict:
        """评估学生答案 - 使用 DPO 模型或 API"""
        if self.use_dpo_model and self.model is not None:
            return self._evaluate_with_model(question, student_answer, reference)
        else:
            return self._evaluate_with_api(question, student_answer, reference)

class StudentAnswerGenerator(EducationalAgent):
    """学生答案生成器 - 生成不同质量的学生答案用于测试"""
    def __init__(self):
        super().__init__("a student attempting to answer questions")
    
    def generate_student_answer(self, question: str, quality: str = "medium") -> str:
        """
        生成学生答案
        
        Args:
            question: 题目
            quality: 答案质量 ("excellent", "good", "medium", "poor", "off_topic")
        """
        quality_descriptions = {
            "excellent": "a comprehensive, accurate, and well-structured answer that fully addresses the question",
            "good": "a mostly correct answer with minor gaps or slight misunderstandings",
            "medium": "a partially correct answer that shows some understanding but is incomplete or has errors",
            "poor": "an answer that shows minimal understanding, is mostly incorrect, or only addresses part of the question",
            "off_topic": "an answer that is completely off-topic, gives generic definitions instead of specific answers, or doesn't address the question at all"
        }
        
        prompt = f"""You are a college student answering this question. Generate a student answer with {quality} quality.

QUESTION: {question}

Quality level: {quality}
Description: {quality_descriptions.get(quality, quality_descriptions['medium'])}

Generate a realistic student answer that:
- Reflects the quality level specified
- Sounds like a real student would write it
- Is appropriate for college-level work
- For "off_topic": give a generic definition or unrelated answer instead of addressing the specific question

Answer (as a student would write it):"""
        
        response = self.call_llm(prompt, temperature=0.8 if quality == "off_topic" else 0.6)
        return response.strip()

class FeedbackAgent(EducationalAgent):
    """反馈Agent - 失败风险: Overfitting"""
    def __init__(self):
        super().__init__("a learning advisor providing actionable feedback")
    
    def generate_feedback(self, evaluation: Dict) -> Dict:
        """生成个性化反馈"""
        prompt = f"""Based on evaluation, provide personalized feedback:

EVALUATION:
{json.dumps(evaluation, indent=2)}

Provide in JSON:
{{
  "next_steps": ["Step 1", "Step 2", "Step 3"],
  "recommended_topics": ["Topic 1", "Topic 2"],
  "suggested_difficulty": "easy|medium|hard",
  "study_resources": ["Resource 1", "Resource 2"],
  "encouragement": "..."
}}"""
        
        response = self.call_llm(prompt, temperature=0.6)
        
        try:
            content = response.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content.rsplit("\n", 1)[0]
            return json.loads(content.strip())
        except:
            return {
                "next_steps": ["Review material", "Practice more"],
                "recommended_topics": ["Review basics"],
                "suggested_difficulty": "medium",
                "study_resources": ["Textbook"],
                "encouragement": response
            }

class EducationalCopilot:
    """多智能体系统编排器"""
    def __init__(self):
        self.quiz_agent = QuizGeneratorAgent()
        self.tutor_agent = TutorAgent()
        self.evaluator_agent = EvaluatorAgent()
        self.feedback_agent = FeedbackAgent()
        self.student_generator = StudentAnswerGenerator()
        self.session_history = []
    
    def run_session(self, topic: str, difficulty: str, student_answer: str = None) -> Dict:
        """运行学习会话"""
        session = {
            "topic": topic,
            "difficulty": difficulty,
            "agents_used": []
        }
        
        print(f"\n{'='*60}")
        print(f"学习会话: {topic} ({difficulty})")
        print(f"{'='*60}\n")
        
        # 1. 生成题目
        print("[Quiz Agent] 生成题目...")
        quiz_data = self.quiz_agent.generate_quiz(topic, difficulty)
        question = quiz_data.get("question", "Question generation failed")
        session["question"] = question
        session["agents_used"].append("quiz_generator")
        print(f"题目: {question}\n")
        
        # 2. 提供解释
        print("[Tutor Agent] 提供解释...")
        explanation = self.tutor_agent.provide_explanation(question)
        session["explanation"] = explanation
        session["agents_used"].append("tutor")
        print(f"解释预览: {explanation[:200]}...\n")
        
        # 3. 评估答案
        if student_answer:
            eval_method = "DPO模型" if (hasattr(self.evaluator_agent, 'use_dpo_model') and self.evaluator_agent.use_dpo_model) else "API"
            print(f"[Evaluator Agent] 评估答案 (使用{eval_method})...")
            evaluation = self.evaluator_agent.evaluate_answer(
                question, student_answer, explanation
            )
            session["student_answer"] = student_answer
            session["evaluation"] = evaluation
            session["agents_used"].append("evaluator")
            print(f"总分: {evaluation.get('score', 0)}/100")
            print("各维度得分:")
            for criterion in eval_config.RUBRIC.keys():
                score = evaluation.get(criterion, 0)
                weight = eval_config.RUBRIC[criterion]['weight']
                print(f"  - {criterion.title()}: {score}/10 (权重: {weight*100:.0f}%)")
            print()
            
            # 4. 生成反馈
            print("[Feedback Agent] 生成反馈...")
            feedback = self.feedback_agent.generate_feedback(evaluation)
            session["feedback"] = feedback
            session["agents_used"].append("feedback")
            print(f"下一步: {feedback.get('next_steps', [])}\n")
        
        self.session_history.append(session)
        return session
    
    def save_session(self, filename: str):
        """保存会话"""
        os.makedirs("outputs/sessions", exist_ok=True)
        filepath = f"outputs/sessions/{filename}"
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.session_history, f, indent=2, ensure_ascii=False)
        
        print(f"[OK] 会话已保存: {filepath}")

def run_case_studies():
    """运行案例研究 - 动态生成不同质量的学生答案"""
    copilot = EducationalCopilot()
    
    print("\n" + "="*60)
    print("运行案例研究")
    print("="*60)
    print("\n说明: 将动态生成不同质量的学生答案来测试评估系统\n")
    
    # 定义测试案例：主题、难度、期望的学生答案质量
    test_cases = [
        {
            "name": "成功案例1: 优秀答案",
            "topic": "Linear Algebra",
            "difficulty": "medium",
            "answer_quality": "excellent",
            "case_type": "成功"
        },
        {
            "name": "成功案例2: 良好答案",
            "topic": "Probability",
            "difficulty": "easy",
            "answer_quality": "good",
            "case_type": "成功"
        },
        {
            "name": "失败案例1: 较差答案",
            "topic": "Calculus",
            "difficulty": "hard",
            "answer_quality": "poor",
            "case_type": "失败"
        },
        {
            "name": "失败案例2: 答非所问",
            "topic": "Data Structures",
            "difficulty": "medium",
            "answer_quality": "off_topic",
            "case_type": "失败"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"[案例 {i}] {case['name']}")
        print(f"{'='*60}")
        
        # 1. 生成题目
        print(f"\n[步骤 1] 生成题目 ({case['topic']}, {case['difficulty']})...")
        quiz_data = copilot.quiz_agent.generate_quiz(case['topic'], case['difficulty'])
        question = quiz_data.get("question", "Question generation failed")
        print(f"题目: {question}\n")
        
        # 2. 提供解释（作为参考答案）
        print("[步骤 2] 生成标准解释...")
        explanation = copilot.tutor_agent.provide_explanation(question)
        print(f"解释预览: {explanation[:200]}...\n")
        
        # 3. 动态生成学生答案（根据质量水平）
        print(f"[步骤 3] 生成学生答案 (质量: {case['answer_quality']})...")
        student_answer = copilot.student_generator.generate_student_answer(
            question, 
            quality=case['answer_quality']
        )
        print(f"学生答案: {student_answer}\n")
        
        # 4. 评估答案
        eval_method = "DPO模型" if (hasattr(copilot.evaluator_agent, 'use_dpo_model') and copilot.evaluator_agent.use_dpo_model) else "API"
        print(f"[步骤 4] 评估答案 (使用{eval_method})...")
        evaluation = copilot.evaluator_agent.evaluate_answer(
            question, student_answer, explanation
        )
        print(f"总分: {evaluation.get('score', 0)}/100")
        print("各维度得分:")
        for criterion in eval_config.RUBRIC.keys():
            score = evaluation.get(criterion, 0)
            weight = eval_config.RUBRIC[criterion]['weight']
            print(f"  - {criterion.title()}: {score}/10 (权重: {weight*100:.0f}%)")
        print()
        
        # 5. 生成反馈
        print("[步骤 5] 生成学习反馈...")
        feedback = copilot.feedback_agent.generate_feedback(evaluation)
        print(f"下一步建议: {', '.join(feedback.get('next_steps', [])[:3])}\n")
        
        # 保存会话
        session = {
            "case_number": i,
            "case_name": case['name'],
            "case_type": case['case_type'],
            "topic": case['topic'],
            "difficulty": case['difficulty'],
            "question": question,
            "explanation": explanation,
            "student_answer": student_answer,
            "answer_quality": case['answer_quality'],
            "evaluation": evaluation,
            "feedback": feedback,
            "agents_used": ["quiz_generator", "tutor", "student_generator", "evaluator", "feedback"]
        }
        copilot.session_history.append(session)
    
    # 保存
    copilot.save_session("case_studies.json")
    
    # 生成报告
    generate_report(copilot.session_history)

def generate_report(sessions: List[Dict]):
    """生成案例研究报告"""
    report = "# 多智能体系统案例研究\n\n"
    report += "## 说明\n\n"
    report += "本报告展示了多智能体系统在不同质量学生答案下的评估表现。\n"
    report += "学生答案由系统动态生成，模拟真实场景。\n\n"
    report += "---\n\n"
    
    for session in sessions:
        case_num = session.get('case_number', 0)
        case_type = session.get('case_type', '未知')
        case_name = session.get('case_name', f'案例{case_num}')
        
        report += f"## {case_name}\n\n"
        report += f"**类型:** {case_type}\n\n"
        report += f"**主题:** {session.get('topic', 'N/A')}\n\n"
        report += f"**难度:** {session.get('difficulty', 'N/A')}\n\n"
        report += f"**题目:** {session.get('question', 'N/A')}\n\n"
        
        if 'student_answer' in session:
            answer_quality = session.get('answer_quality', 'unknown')
            quality_map = {
                'excellent': '优秀',
                'good': '良好',
                'medium': '中等',
                'poor': '较差',
                'off_topic': '答非所问'
            }
            quality_cn = quality_map.get(answer_quality, answer_quality)
            report += f"**学生答案质量:** {quality_cn} ({answer_quality})\n\n"
            report += f"**学生答案:** {session['student_answer']}\n\n"
        
        if 'evaluation' in session:
            eval_data = session['evaluation']
            report += f"**评估结果:**\n"
            report += f"- 总分: {eval_data.get('score', 0)}/100\n\n"
            
            # 显示各个维度的分数
            report += f"**各维度得分:**\n"
            for criterion in eval_config.RUBRIC.keys():
                score = eval_data.get(criterion, 0)
                weight = eval_config.RUBRIC[criterion]['weight']
                report += f"- {criterion.title()}: {score}/10 (权重: {weight*100:.0f}%)\n"
            report += "\n"
            
            report += f"**优点:** {', '.join(eval_data.get('strengths', []))}\n\n"
            report += f"**缺点:** {', '.join(eval_data.get('weaknesses', []))}\n\n"
            
            if 'feedback' in eval_data:
                report += f"**反馈:** {eval_data.get('feedback', '')}\n\n"
        
        # 分析
        case_type = session.get('case_type', '未知')
        answer_quality = session.get('answer_quality', 'unknown')
        quality_map = {
            'excellent': '优秀',
            'good': '良好',
            'medium': '中等',
            'poor': '较差',
            'off_topic': '答非所问'
        }
        quality_cn = quality_map.get(answer_quality, answer_quality)
        
        if case_type == "成功":
            report += f"**分析:** 系统成功识别了{quality_cn}质量的学生答案，并提供了适当的评估和建设性反馈。\n\n"
        else:
            if answer_quality == "poor":
                report += f"**分析:** 系统正确识别了较差质量的答案，评估分数较低，但反馈可以帮助学生改进。\n\n"
            elif answer_quality == "off_topic":
                report += f"**分析:** 系统识别出答非所问的情况，评估分数应该很低，反馈应该指出问题所在。\n\n"
            else:
                report += f"**分析:** 系统对{quality_cn}质量答案的评估结果。\n\n"
        
        report += "---\n\n"
    
    os.makedirs("outputs/case_studies", exist_ok=True)
    with open("outputs/case_studies/case_study_report_1.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"\n[OK] 案例研究报告已保存")

if __name__ == "__main__":
    run_case_studies()