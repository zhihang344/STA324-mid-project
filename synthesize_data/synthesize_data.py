#!/usr/bin/env python3
"""
数据合成脚本 - 基于种子数据生成数学训练数据
使用三种纯CPU方法从种子数据合成约 1000 条训练数据

方法：
  1. 数值变异 (Numerical Perturbation)
  2. 模板泛化 (Template Generalization)
  3. 组合扰动 (Combined Perturbation)

输入格式：chat-style JSONL {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
输出格式：
  - synthesized_standard.jsonl   (标准 SFT chat 格式)
  - synthesized_with_reasoning.jsonl (含 reasoning 的 chat 格式)

使用方法：
  /home/ubuntu/miniconda3/envs/llm/bin/python synthesize_data.py
"""

import json
import re
import random
import os
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from typing import Optional

# ============================================================
# 配置
# ============================================================

@dataclass
class Config:
    # 种子数据路径
    seed_data_path: str = "/home/ubuntu/12313311/project/synthesize_data/final_reasoning_sft_train.jsonl"
    output_dir: str = "/home/ubuntu/12313311/project/synthesize_data"

    target_count: int = 100
    min_count: int = 80
    max_count: int = 120

    # 各方法的目标数量
    method1_target: int = 10   # 数值变异
    method2_target: int = 10   # 模板泛化
    method3_target: int = 10   # 组合扰动

    # 质量过滤参数
    max_jaccard_similarity: float = 0.85
    internal_dedup_threshold: float = 0.92
    min_question_length: int = 20
    max_question_length: int = 2000
    max_answer_length: int = 200

    # 随机种子
    random_seed: int = 42


cfg = Config()
random.seed(cfg.random_seed)

# ============================================================
# 工具函数
# ============================================================

def load_seed_data(path: str) -> list[dict]:
    """
    加载种子数据，提取标准字段
    返回: [{"question": str, "answer": str, "assistant_content": str}, ...]
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            messages = item.get("messages", [])

            # 提取 user 内容作为 question
            question = ""
            assistant_content = ""
            for msg in messages:
                if msg.get("role") == "user":
                    question = msg.get("content", "")
                elif msg.get("role") == "assistant":
                    assistant_content = msg.get("content", "")

            if not question:
                continue

            # 从 assistant 内容中提取答案 (\boxed{...})
            answer = extract_answer(assistant_content)

            data.append({
                "question": question,
                "answer": answer,
                "assistant_content": assistant_content,
            })

    print(f"[INFO] 加载种子数据: {len(data)} 条")
    return data


def extract_answer(assistant_content: str) -> str:
    """从 assistant 内容中提取 \boxed{} 答案"""
    matches = re.findall(r'\\boxed\{([^}]+)\}', assistant_content)
    if matches:
        # 取最后一个（通常是最终答案）
        return matches[-1].strip()
    return ""


def extract_numbers(text: str) -> list[tuple[str, float, int, int]]:
    """
    从文本中提取数值
    返回: [(原始字符串, 数值, 起始位置, 结束位置), ...]
    支持：整数、小数、分数、百分数、货币、LaTeX 格式数、带逗号的大数
    """
    patterns = [
        # LaTeX 数字: \times 10^5 或 \, 格式
        (r'(?:\\d+(?:\.\d+)?\s*(?:\\times\s*\d+(?:\.\d+)?\s*\^?\s*\d+)?)', None),
        # 货币金额: $1,234.56
        (r'[\$\£\€\¥][\d,]+(?:\.\d+)?', None),
        # 百分数: 45%
        (r'\d+(?:,\d+)*(?:\.\d+)?%', None),
        # 分数: 3/4
        (r'\d+/\d+', None),
        # 带逗号的大数: 1,234,567
        (r'\d{1,3}(?:,\d{3})+(?:\.\d+)?', None),
        # 小数: 3.14
        (r'\d+\.\d+', None),
        # 整数
        (r'\d+', None),
    ]

    # 简化：用单一正则匹配
    results = []
    seen_positions = set()

    # 先处理 LaTeX 表达式 \d+ \times \d+^\d+
    latex_pattern = r'\\(?:d+|d+\.\d+|d+(?:\.\d+)?\s*\\times\s*10\^\d+)'
    for match in re.finditer(r'\\d+(?:\.\d+)?(?:\s*\\times\s*10\^(\d+))?', text):
        start, end = match.start(), match.end()
        if (start, end) in seen_positions:
            continue
        raw = match.group()
        # 提取数字
        nums = re.findall(r'(\d+(?:\.\d+)?)', raw)
        if nums:
            try:
                base_val = float(nums[0])
                if len(nums) > 1:
                    exp = int(nums[1])
                    base_val *= (10 ** exp)
                seen_positions.add((start, end))
                results.append((raw, base_val, start, end))
            except (ValueError, OverflowError):
                continue

    # 标准数值
    std_patterns = [
        (r'[\$\£\€\¥][\d,]+(?:\.\d+)?', None),
        (r'\d+(?:,\d+)*(?:\.\d+)?%', None),
        (r'\d+/\d+', None),
        (r'\d{1,3}(?:,\d{3})+(?:\.\d+)?', None),
        (r'\d+\.\d+', None),
        (r'\d+', None),
    ]

    for pattern in std_patterns:
        for match in re.finditer(pattern[0], text):
            start, end = match.start(), match.end()
            if (start, end) in seen_positions:
                continue
            seen_positions.add((start, end))

            raw = match.group()
            clean = raw.replace(',', '').replace('$', '').replace('£', '').replace('€', '').replace('¥', '').replace('%', '')

            if '/' in clean:
                parts = clean.split('/')
                if len(parts) == 2 and parts[1] != '0':
                    try:
                        value = float(parts[0]) / float(parts[1])
                        results.append((raw, value, start, end))
                    except (ValueError, ZeroDivisionError):
                        continue
            else:
                try:
                    value = float(clean)
                    results.append((raw, value, start, end))
                except ValueError:
                    continue

    # 排除年份范围：年份通常是 4 位数且在特定范围
    filtered = []
    for raw, val, start, end in results:
        # 排除明显是年份的数字 (1500-2100 且前后有空格或标点)
        if 1500 <= val <= 2100 and len(raw) == 4:
            prev_char = text[start - 1] if start > 0 else ''
            next_char = text[end] if end < len(text) else ''
            if prev_char in ' \n\t' or next_char in ' \n\t.,;:':
                # 检查上下文是否有年份关键词
                context = text[max(0, start-20):min(len(text), end+20)].lower()
                year_keywords = ['year', 'in ', 'jan ', 'dec ', '19', '20']
                if any(kw in context for kw in year_keywords):
                    continue
        filtered.append((raw, val, start, end))

    filtered.sort(key=lambda x: x[2])
    return filtered


def generate_perturbed_number(original_value: float) -> tuple[float, str]:
    """
    生成合理的扰动数值
    返回 (新数值, 格式化字符串)
    """
    if original_value == 0:
        return random.choice([1, 2, 5, 10]), "1"

    abs_val = abs(original_value)

    # 根据数值大小决定扰动幅度
    if abs_val < 1:
        factor = random.uniform(0.3, 3.0)
    elif abs_val < 10:
        factor = random.uniform(0.6, 1.8)
    elif abs_val < 100:
        factor = random.uniform(0.5, 2.0)
    else:
        factor = random.uniform(0.5, 2.0)

    new_value = original_value * factor

    # 对于整数值保持整数
    if original_value == int(original_value) and abs(original_value) < 10000:
        new_value = max(1, round(new_value))

    return new_value, format_number(new_value)


def format_number(value: float) -> str:
    """格式化数值"""
    if value == int(value) and abs(value) < 1e9:
        return str(int(value))
    return f"{value:.2f}".rstrip('0').rstrip('.')


def perturb_question(question: str, value_mapping: dict[float, tuple[str, float]]) -> str:
    """
    根据数值映射替换题目中的数值
    value_mapping: {old_value: (new_raw_string, new_value)}
    """
    numbers = extract_numbers(question)
    if not numbers:
        return question

    result = question
    # 从后往前替换
    numbers_sorted = sorted(numbers, key=lambda x: x[2], reverse=True)

    for raw, orig_value, start, end in numbers_sorted:
        if orig_value in value_mapping:
            new_raw, new_value = value_mapping[orig_value]
            result = result[:start] + new_raw + result[end:]

    return result


def jaccard_similarity(s1: str, s2: str) -> float:
    """计算 Jaccard 相似度（基于字符 bigram）"""
    if len(s1) < 2 or len(s2) < 2:
        return 0.0
    set1 = set(s1[i:i+2] for i in range(len(s1) - 1))
    set2 = set(s2[i:i+2] for i in range(len(s2) - 1))
    if not set1 or not set2:
        return 0.0
    intersection = set1 & set2
    union = set1 | set2
    return len(intersection) / len(union) if union else 0.0


def filter_invalid_answer(answer: str) -> bool:
    """检查答案是否有效"""
    answer = answer.strip()
    if not answer:
        return True
    if len(answer) > cfg.max_answer_length:
        return True

    # 清理后尝试解析
    clean = answer.replace(',', '').replace('$', '').replace('£', '').replace('€', '').replace('¥', '').replace('%', '')
    clean = clean.replace('\\', '').replace('text', '').replace('mathrm', '')
    try:
        float(clean)
        return False
    except ValueError:
        pass

    # 常见有效模式
    if re.match(r'^-?\d+(\.\d+)?$', answer):
        return False
    if answer.lower() == 'none':
        return False
    if re.match(r'^\d+/\d+$', answer):
        return False
    # LaTeX 格式
    if re.match(r'^\d+\s*\\times\s*\d+', answer):
        return False
    if re.match(r'^\\frac\{', answer):
        return False

    return True


# ============================================================
# 方法 1: 数值变异
# ============================================================

def method1_numerical_perturbation(data: list[dict], target: int) -> list[dict]:
    """
    数值变异：识别题目中的数值，替换为合理的新数值
    """
    print(f"\n[方法1] 数值变异 - 目标: {target} 条")
    results = []

    # 筛选有数值的种子
    suitable = [(i, d) for i, d in enumerate(data) if extract_numbers(d['question'])]
    random.shuffle(suitable)

    # 每个种子生成 2-3 个变体
    samples_needed = []
    idx = 0
    while len(samples_needed) < target * 2 and idx < len(suitable):
        orig_idx, sample = suitable[idx]
        n_variants = random.choice([2, 3])
        for _ in range(n_variants):
            samples_needed.append((orig_idx, sample))
        idx += 1

    for orig_idx, sample in samples_needed:
        if len(results) >= target:
            break

        question = sample['question']
        numbers = extract_numbers(question)
        if not numbers:
            continue

        # 过滤掉年份
        numbers = [(r, v, s, e) for r, v, s, e in numbers
                   if not (1500 <= v <= 2100 and len(r) == 4)]

        if not numbers:
            continue

        # 选择 1-3 个数值变异
        n_to_perturb = min(len(numbers), random.randint(1, min(3, len(numbers))))
        selected = random.sample(numbers, n_to_perturb)

        # 生成映射
        value_map = {}
        for raw, orig_val, start, end in selected:
            new_val, new_str = generate_perturbed_number(orig_val)
            if orig_val == new_val:
                continue
            # 保持格式
            if '%' in raw:
                new_str += '%'
            if '$' in raw:
                new_str = '$' + new_str
            if '£' in raw:
                new_str = '£' + new_str
            if '¥' in raw:
                new_str = '¥' + new_str

            value_map[orig_val] = (new_str, new_val)

        if not value_map:
            continue

        # 生成变异题目
        new_question = perturb_question(question, value_map)

        # 计算新答案
        new_answer = compute_perturbed_answer(sample['answer'], value_map)

        results.append({
            "question": new_question,
            "answer": new_answer,
            "synthesis_method": "numerical_perturbation",
            "source_seed_id": str(orig_idx),
        })

    print(f"  -> 生成: {len(results)} 条")
    return results


def compute_perturbed_answer(original_answer: str, value_map: dict) -> str:
    """根据数值映射计算新答案"""
    clean = original_answer.strip().replace(',', '')
    try:
        answer_val = float(clean)
    except ValueError:
        return original_answer

    # 如果答案值在映射中，直接替换
    if answer_val in value_map:
        return format_number(value_map[answer_val][1])

    # 用比例关系计算
    ratios = []
    for orig_val, (new_raw, new_val) in value_map.items():
        if orig_val != 0:
            ratios.append(new_val / orig_val)

    if ratios:
        median_ratio = sorted(ratios)[len(ratios) // 2]
        new_answer = answer_val * median_ratio
        # 保持原始精度
        if '.' not in original_answer.strip():
            return str(round(new_answer))
        return format_number(new_answer)

    return original_answer


# ============================================================
# 方法 2: 模板泛化
# ============================================================

ENTITY_REPLACEMENTS = {
    # 人名
    'ruby': ['alice', 'bob', 'charlie', 'diana', 'edward', 'fiona'],
    'sam': ['tom', 'jerry', 'mike', 'anna', 'peter', 'lily'],
    'jo': ['sarah', 'david', 'lisa', 'mark', 'kate', 'steve'],
    'john': ['paul', 'mary', 'tom', 'susan', 'bill', 'rachel'],
    'jane': ['rose', 'chris', 'amy', 'phil', 'zoe', 'harry'],
    'janet': ['cathy', 'brad', 'donna', 'rick', 'laura', 'kevin'],
    'alex': ['drew', 'casey', 'morgan', 'jordan', 'sam', 'pat'],

    # 场景/物品
    'face masks': ['handmade candles', 'wooden toys', 'knitted scarves', 'chocolate boxes'],
    'masks': ['candles', 'toys', 'scarves', 'boxes', 'bowls'],
    'ducks': ['chickens', 'goats', 'hens', 'geese', 'rabbits'],
    'eggs': ['apples', 'oranges', 'tomatoes', 'pears', 'mangoes'],
    'cars': ['trucks', 'bikes', 'buses', 'trains', 'boats'],
    'plane': ['helicopter', 'drone', 'rocket', 'balloon', 'glider'],
    'gallons': ['liters', 'quarts', 'pints', 'cups'],
    'tea': ['juice', 'water', 'lemonade', 'milk', 'soda'],
    'students': ['children', 'pupils', 'kids', 'guests', 'visitors'],
    'jewelry': ['furniture', 'electronics', 'artwork', 'antiques'],
    'wire': ['cable', 'pipe', 'rope', 'tube', 'bar'],
    'cone': ['pyramid', 'cylinder', 'prism', 'sphere'],
    'factory': ['workshop', 'studio', 'plant', 'mill'],
    'coins': ['cards', 'dice', 'tiles', 'tokens', 'chips'],
    'boxes': ['bins', 'crates', 'bags', 'packets'],
    'apples': ['oranges', 'bananas', 'pears', 'grapes'],

    # 场景动词
    'baking': ['cooking', 'grilling', 'roasting', 'frying'],
    'making': ['building', 'crafting', 'creating', 'assembling'],
    'driving': ['flying', 'sailing', 'walking', 'cycling'],
}


def method2_template_generalization(data: list[dict], target: int) -> list[dict]:
    """
    模板泛化：替换题目中的实体和场景
    """
    print(f"\n[方法2] 模板泛化 - 目标: {target} 条")
    results = []

    random.shuffle(data)

    for sample in data:
        if len(results) >= target:
            break

        question = sample['question']
        question_lower = question.lower()

        # 找到可替换的实体
        applied = False
        new_question = question

        # 打乱实体顺序以获得多样性
        items = list(ENTITY_REPLACEMENTS.items())
        random.shuffle(items)

        for entity, alternatives in items:
            if entity in question_lower:
                replacement = random.choice(alternatives)
                pattern = re.compile(re.escape(entity), re.IGNORECASE)
                if entity[0].isupper():
                    replacement = replacement.capitalize()
                new_question = pattern.sub(replacement, new_question, count=1)
                applied = True
                break

        if not applied:
            continue

        results.append({
            "question": new_question,
            "answer": sample['answer'],
            "synthesis_method": "template_generalization",
            "source_seed_id": str(id(sample)),
        })

    print(f"  -> 生成: {len(results)} 条")
    return results


# ============================================================
# 方法 3: 组合扰动
# ============================================================

def method3_combined_perturbation(data: list[dict], target: int) -> list[dict]:
    """
    组合扰动：先数值变异 + 模板泛化
    """
    print(f"\n[方法3] 组合扰动 - 目标: {target} 条")
    results = []

    suitable = [(i, d) for i, d in enumerate(data) if extract_numbers(d['question'])]
    random.shuffle(suitable)

    for orig_idx, sample in suitable:
        if len(results) >= target:
            break

        question = sample['question']
        numbers = extract_numbers(question)

        # 过滤年份
        numbers = [(r, v, s, e) for r, v, s, e in numbers
                   if not (1500 <= v <= 2100 and len(r) == 4)]

        if not numbers:
            continue

        # 步骤 1: 数值变异
        n_to_perturb = min(len(numbers), random.randint(1, 2))
        selected = random.sample(numbers, n_to_perturb)

        value_map = {}
        for raw, orig_val, start, end in selected:
            new_val, new_str = generate_perturbed_number(orig_val)
            if orig_val == new_val:
                continue
            if '%' in raw:
                new_str += '%'
            if '$' in raw:
                new_str = '$' + new_str
            value_map[orig_val] = (new_str, new_val)

        if not value_map:
            continue

        new_question = perturb_question(question, value_map)

        # 步骤 2: 模板泛化
        new_question_lower = new_question.lower()
        for entity, alternatives in ENTITY_REPLACEMENTS.items():
            if entity in new_question_lower:
                replacement = random.choice(alternatives)
                pattern = re.compile(re.escape(entity), re.IGNORECASE)
                if entity[0].isupper():
                    replacement = replacement.capitalize()
                new_question = pattern.sub(replacement, new_question, count=1)
                break

        # 计算新答案
        new_answer = compute_perturbed_answer(sample['answer'], value_map)

        results.append({
            "question": new_question,
            "answer": new_answer,
            "synthesis_method": "combined",
            "source_seed_id": str(orig_idx),
        })

    print(f"  -> 生成: {len(results)} 条")
    return results


# ============================================================
# 质量过滤和去重
# ============================================================

def quality_filter(data: list[dict], seed_data: list[dict]) -> list[dict]:
    """质量过滤 + 去重"""
    print(f"\n[质量过滤] 输入: {len(data)} 条")

    # 构建种子数据的 question 集合
    seed_questions = set(d['question'].strip() for d in seed_data)

    filtered = []
    seen_questions = set()

    stats = {'empty': 0, 'too_short': 0, 'too_long': 0, 'invalid_answer': 0,
             'duplicate_seed': 0, 'duplicate_internal': 0, 'kept': 0}

    for item in data:
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()

        if not question or not answer:
            stats['empty'] += 1
            continue
        if len(question) < cfg.min_question_length:
            stats['too_short'] += 1
            continue
        if len(question) > cfg.max_question_length:
            stats['too_long'] += 1
            continue
        if filter_invalid_answer(answer):
            stats['invalid_answer'] += 1
            continue

        # 与种子数据去重
        if question in seed_questions:
            stats['duplicate_seed'] += 1
            continue
        seed_similar = False
        for sq in seed_questions:
            if jaccard_similarity(question, sq) > cfg.max_jaccard_similarity:
                seed_similar = True
                break
        if seed_similar:
            stats['duplicate_seed'] += 1
            continue

        # 内部去重
        if question in seen_questions:
            stats['duplicate_internal'] += 1
            continue
        internal_similar = False
        for sq in seen_questions:
            if jaccard_similarity(question, sq) > cfg.internal_dedup_threshold:
                internal_similar = True
                break
        if internal_similar:
            stats['duplicate_internal'] += 1
            continue

        seen_questions.add(question)
        filtered.append(item)
        stats['kept'] += 1

    print(f"  空: {stats['empty']}, 过短: {stats['too_short']}, 过长: {stats['too_long']}")
    print(f"  无效答案: {stats['invalid_answer']}, 种子重复: {stats['duplicate_seed']}, 内部重复: {stats['duplicate_internal']}")
    print(f"  -> 保留: {stats['kept']} 条")
    return filtered


# ============================================================
# 构建 Chat 格式输出
# ============================================================

def build_standard_chat_item(item: dict) -> dict:
    """构建标准 SFT chat 格式"""
    return {
        "messages": [
            {"role": "user", "content": item['question']},
            {"role": "assistant", "content": item['answer']},
        ],
        "synthesis_method": item['synthesis_method'],
        "source_seed_id": item['source_seed_id'],
    }


def build_reasoning_chat_item(item: dict) -> dict:
    """构建含 reasoning 的 chat 格式"""
    question = item['question']
    answer = item['answer']

    # 构建 reasoning 内容（模仿原数据格式）
    reasoning_text = build_reasoning_content(question, answer)

    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reasoning_text},
        ],
        "synthesis_method": item['synthesis_method'],
        "source_seed_id": item['source_seed_id'],
    }


def build_reasoning_content(question: str, answer: str) -> str:
    """构建 reasoning 格式内容"""
    # 提取题目中的关键数值
    numbers = extract_numbers(question)

    # 构建 reasoning 文本
    parts = ["Let me solve this step by step.", ""]

    # 列出已知信息
    if numbers:
        vals = [f"{r} ({format_number(v)})" for r, v, _, _ in numbers[:5]]
        parts.append(f"Given values: {', '.join(vals)}.")
        parts.append("")

    # 通用解题思路
    q_lower = question.lower()

    if any(kw in q_lower for kw in ['how many', 'how much', 'what is', 'find']):
        parts.append("I need to find the answer by working through the problem.")

    if any(kw in q_lower for kw in ['percent', '%']):
        if numbers and len(numbers) >= 2:
            base = numbers[-1]
            pct_match = re.search(r'(\d+(?:\.\d+)?)\s*%', question)
            if pct_match:
                pct = float(pct_match.group(1))
                result = base[1] * pct / 100
                parts.append(f"Step 1: Calculate {pct}% of {format_number(base[1])}")
                parts.append(f"Step 2: {format_number(base[1])} * {pct} / 100 = {format_number(result)}")

    if any(kw in q_lower for kw in ['each', 'per', 'every']):
        if len(numbers) >= 2:
            parts.append(f"Step 1: Divide {format_number(numbers[0][1])} by {format_number(numbers[1][1])}")
            result = numbers[0][1] / numbers[1][1]
            parts.append(f"Step 2: Result = {format_number(result)}")

    parts.append("")
    parts.append(f"Therefore, the answer is \\boxed{{{answer}}}.")

    return "\n".join(parts)


# ============================================================
# 保存与报告
# ============================================================

def save_results(data: list[dict], path: str):
    """保存 JSONL"""
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"[INFO] 保存: {path} ({len(data)} 条)")


def save_report(method_counts: dict, quality_stats: dict, output_dir: str):
    """保存统计报告"""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    report = {
        "timestamp": ts,
        "seed_data": cfg.seed_data_path,
        "methods": method_counts,
        "total": sum(method_counts.values()),
        "quality": quality_stats,
    }

    json_path = os.path.join(output_dir, "synthesis_report.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    txt_path = os.path.join(output_dir, "synthesis_report.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("数据合成报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"时间: {ts}\n")
        f.write(f"种子数据: {cfg.seed_data_path}\n\n")
        f.write("--- 方法统计 ---\n")
        for method, count in method_counts.items():
            f.write(f"  {method}: {count} 条\n")
        f.write(f"  总计: {sum(method_counts.values())} 条\n\n")
        f.write("--- 质量统计 ---\n")
        for key, val in quality_stats.items():
            f.write(f"  {key}: {val}\n")

    print(f"[INFO] 报告: {json_path}, {txt_path}")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("数学数据合成工具")
    print("=" * 60)

    # 1. 加载种子数据
    seed_data = load_seed_data(cfg.seed_data_path)
    if not seed_data:
        print("[ERROR] 种子数据为空!")
        sys.exit(1)

    # 2. 方法 1: 数值变异
    print("\n" + "-" * 40)
    m1 = method1_numerical_perturbation(seed_data, cfg.method1_target)

    # 3. 方法 2: 模板泛化
    print("\n" + "-" * 40)
    m2 = method2_template_generalization(seed_data, cfg.method2_target)

    # 4. 方法 3: 组合扰动
    print("\n" + "-" * 40)
    m3 = method3_combined_perturbation(seed_data, cfg.method3_target)

    # 5. 合并
    print("\n" + "=" * 40)
    all_results = m1 + m2 + m3
    print(f"[合并] 总计: {len(all_results)} 条")

    method_counts = Counter(r['synthesis_method'] for r in all_results)
    for method, count in method_counts.items():
        print(f"  {method}: {count}")

    # 6. 质量过滤
    print("\n" + "=" * 40)
    filtered = quality_filter(all_results, seed_data)

    # 调整数量
    if len(filtered) > cfg.max_count:
        random.shuffle(filtered)
        filtered = filtered[:cfg.max_count]

    if len(filtered) < cfg.min_count:
        print(f"[WARN] 数据不足，放宽过滤条件...")
        cfg.max_jaccard_similarity = 0.92
        cfg.internal_dedup_threshold = 0.97
        filtered2 = quality_filter(all_results, seed_data)
        if len(filtered2) > len(filtered):
            filtered = filtered2[:cfg.max_count]

    print(f"\n[最终] 输出: {len(filtered)} 条")

    # 7. 生成两个版本
    print("\n" + "=" * 40)

    standard_results = [build_standard_chat_item(item) for item in filtered]
    reasoning_results = [build_reasoning_chat_item(item) for item in filtered]

    # 8. 保存
    output_dir = cfg.output_dir
    std_path = os.path.join(output_dir, "synthesized_standard.jsonl")
    rsn_path = os.path.join(output_dir, "synthesized_with_reasoning.jsonl")

    save_results(standard_results, std_path)
    save_results(reasoning_results, rsn_path)

    # 9. 报告
    quality_stats = {
        "输入总数": len(all_results),
        "过滤后": len(filtered),
        "过滤率": f"{(1 - len(filtered)/max(len(all_results),1))*100:.1f}%",
    }
    save_report(dict(method_counts), quality_stats, output_dir)

    # 10. 抽样检查
    print("\n" + "=" * 60)
    print("抽样检查 (标准格式):")
    for item in standard_results[:3]:
        q = item['messages'][0]['content'][:80]
        a = item['messages'][1]['content'][:50]
        print(f"  Q: {q}...")
        print(f"  A: {a}...")
        print()

    print("=" * 60)
    print("完成!")
    print(f"  标准格式: {std_path}")
    print(f"  Reasoning: {rsn_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
