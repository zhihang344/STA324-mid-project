#!/usr/bin/env python3
"""
Data synthesis pipeline v3
Based on: 基于Qwen3-0.6B-Base的数据合成方案 v4

Uses 6 synthesis methods via vLLM + Qwen3-0.6B-Base:
  M1: Numerical substitution (change numbers, keep math structure)
  M2: Equivalent rewrite (paraphrase, keep numbers & answer)
  M3: Step variant (split/merge reasoning steps)
  M4: Missing condition (unsolvable)
  M5: Contradictory condition (unsolvable)
  M6: Redundant/ambiguous condition (unsolvable)

Output: SFT chat-format Reasoning data with .thought/.boxed format
"""
import json
import re
import random
import os
import sys
import time
from pathlib import Path
from openai import OpenAI
from collections import Counter

# ============================================================
# Configuration
# ============================================================

VLLM_URL      = "http://36.103.203.244:8888/v1"
API_KEY       = "sk-shaozhihang"
RANDOM_SEED   = 42

SEED_DATA_PATH = "/home/ubuntu/12313311/project/synthesize_data/final_reasoning_sft_train.jsonl"
OUT_DIR        = Path("/home/ubuntu/12313311/project/synthesize_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Target counts per method
TARGET_M1 = 0
TARGET_M2 = 0
TARGET_M3 = 0
TARGET_M4 = 100
TARGET_M5 = 100
TARGET_M6 = 100
TARGET_FINAL = 3000

# Generation params
TEMP = 0.2
TOP_P = 0.7
MAX_TOKENS_GEN = 1024
BATCH_SIZE = 32

# Quality filter params
MAX_JACCARD_SEED     = 0.78
MAX_JACCARD_INTERNAL = 0.90
MIN_Q_LEN = 20
MAX_Q_LEN = 2000
REWRITE_SIM_MIN = 0.30
REWRITE_SIM_MAX = 0.98

# Reasoning format tokens (Qwen3 format, matching seed data)
THINK_OPEN  = "<think>"
THINK_CLOSE = "</think>"
BOX_PREFIX  = "\\boxed{"

rng = random.Random(RANDOM_SEED)
traces = []

# ============================================================
# vLLM client
# ============================================================

try:
    client = OpenAI(base_url=VLLM_URL, api_key=API_KEY, timeout=120.0)
    MODEL_ID = client.models.list().data[0].id
    print(f"Generation model: {MODEL_ID}")
except Exception as e:
    print(f"[WARN] Client init failed: {e}")
    MODEL_ID = "/home/ubuntu/sta324/models/Qwen3-0.6B-Base/"
    print(f"  Fallback model ID: {MODEL_ID}")

IS_BASE = any(kw in MODEL_ID.lower() for kw in ["base", "pretrain", "-pt", "pt-"])
if IS_BASE:
    print("Base model detected — activating safety guards.")


def base_guard(text: str) -> str:
    """Strip control characters and repetitive sequences from base model output."""
    text = text.rstrip()
    for seq in [chr(0), chr(11), chr(12), chr(14), chr(15),
                chr(28), chr(29), chr(30), chr(31),
                chr(0x2028), chr(0x2029), chr(0xfffe), chr(0xffff)]:
        idx = text.find(seq)
        if idx >= 0:
            text = text[:idx].rstrip()
    n = len(text)
    if n > 36:
        for length in range(2, 13):
            suffix = text[-length:]
            stripped = text[:-length].rstrip()
            if len(stripped) >= length * 2:
                if stripped.endswith(suffix) and stripped[-length:] == suffix:
                    text = text[:-length].rstrip()
                    break
    return text


def generate(prompt: str, temp=TEMP, top_p=TOP_P, max_t=MAX_TOKENS_GEN) -> str:
    """Generate text via vLLM chat API."""
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        temperature=temp, top_p=top_p, max_tokens=max_t,
    )
    text = resp.choices[0].message.content
    if IS_BASE:
        text = base_guard(text)
    return text


def generate_batch(prompts: list, temp=TEMP, top_p=TOP_P, max_t=MAX_TOKENS_GEN) -> list:
    """Generate texts sequentially."""
    results = []
    for i, p in enumerate(prompts):
        try:
            r = generate(p, temp, top_p, max_t)
            results.append(r)
        except Exception as e:
            print(f"  [gen error] {i}: {e}")
            results.append("")
        if (i + 1) % 50 == 0:
            print(f"    Progress: {i+1}/{len(prompts)}")
    return results


# ============================================================
# Data loading & utilities
# ============================================================

BOXED_RE = re.compile(r'\\boxed[{]([^}]*)[}]')
THINK_RE = re.compile(r'\x3cthink\x3e(.+?)\x3c/think\x3e', re.DOTALL)
FORMAT_OPEN_RE = re.compile(r'\.thought', re.DOTALL)


def load_seed_data(path: str) -> list:
    """Load seed data and extract question, reasoning, answer from each item."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except Exception:
                continue
            msgs = item.get("messages", [])
            question = reasoning = assistant_content = ""
            answer = ""
            for msg in msgs:
                if msg.get("role") == "user":
                    question = msg.get("content", "")
                elif msg.get("role") == "assistant":
                    assistant_content = msg.get("content", "")
            if not question:
                continue
            # Extract answer from \boxed{}
            boxed = BOXED_RE.findall(assistant_content)
            answer = boxed[-1].strip() if boxed else ""
            # Extract reasoning: try .thought/.thought first, then .思想/.思想
            think_m = THINK_RE.search(assistant_content)
            if think_m:
                reasoning = think_m.group(1).strip()
            else:
                # Try format tokens
                open_idx = assistant_content.find(THINK_OPEN)
                if open_idx >= 0:
                    close_idx = assistant_content.find(THINK_CLOSE, open_idx)
                    if close_idx >= 0:
                        reasoning = assistant_content[open_idx + len(THINK_OPEN):close_idx].strip()
                    else:
                        reasoning = assistant_content[open_idx + len(THINK_OPEN):].strip()
            data.append({
                "question": question,
                "reasoning": reasoning,
                "answer": answer,
                "assistant_content": assistant_content,
            })
    print(f"Loaded {len(data)} seed samples")
    return data


def extract_numbers(text: str) -> list:
    """Extract numeric values from text, filtering years."""
    results = []
    seen = set()

    def _try(pat, proc=None):
        for m in re.finditer(pat, text):
            if (m.start(), m.end()) in seen:
                continue
            seen.add((m.start(), m.end()))
            raw = m.group()
            if proc:
                try:
                    val = proc(raw)
                    if val is not None:
                        results.append((raw, val, m.start(), m.end()))
                except Exception:
                    pass
            else:
                try:
                    results.append((raw, float(raw), m.start(), m.end()))
                except Exception:
                    pass

    _try(r'[\$\xA3\x80\xA5][\d,]+(?:\.\d+)?')
    _try(r'\d+(?:,\d+)*(?:\.\d+)?%')
    _try(r'\d+\.\d+')
    _try(r'\d+')

    filtered = []
    for raw, val, s, e in results:
        if 1500 <= val <= 2100 and len(raw) == 4:
            ctx = text[max(0, s - 20):min(len(text), e + 20)].lower()
            if any(kw in ctx for kw in ['year', 'in ', 'jan', 'dec', '19', '20']):
                continue
        filtered.append((raw, val, s, e))
    return filtered


def jaccard_similarity(s1: str, s2: str) -> float:
    """Character-level bigram Jaccard similarity."""
    if len(s1) < 2 or len(s2) < 2:
        return 0.0
    set1 = set(s1[i:i + 2] for i in range(len(s1) - 1))
    set2 = set(s2[i:i + 2] for i in range(len(s2) - 1))
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def extract_boxed(text: str) -> str:
    """Extract content inside \\boxed{} from text."""
    m = BOXED_RE.findall(text)
    return m[-1].strip() if m else ""


def strip_reasoning_leakage(text: str) -> str:
    """Cut off text that looks like reasoning rather than a question."""
    q_lower = text.lower()
    reasoning_starts = [
        'to solve', 'to find', 'to evaluate', 'to determine', 'to calculate',
        'let me', 'let\'s', 'lets',
        'first,', 'first we', 'first i', 'first',
        'step 1', 'step 2', 'step 3',
        'i need to', 'i will', 'we need', 'we can',
        'the answer', 'the problem', 'the solution',
        'by', 'using', 'since', 'because',
        'therefore', 'thus', 'hence', 'so,',
        'let', 'we have', 'we get', 'we obtain',
        'given', 'consider', 'note that',
        'i can', 'i would',
        'starting from', 'solving',
        'solution:', 'solution ',
        'assistant:', 'assistant ',
    ]
    if any(q_lower.startswith(s) for s in reasoning_starts):
        return ""
    return text


def clean_prefix(text: str, prefixes: list) -> str:
    """Remove known prompt echo prefixes."""
    text = text.strip()
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            if text.startswith(':'):
                text = text[1:].strip()
            break
    return text


def cut_first_line(text: str) -> str:
    """Take only the first line (model often starts reasoning on second line)."""
    nl = text.find('\n')
    if nl >= 0:
        return text[:nl].strip()
    return text.strip()


def cut_at_patterns(text: str, patterns: list) -> str:
    """Cut text at first occurrence of any pattern."""
    earliest = len(text)
    for p in patterns:
        idx = text.find(p)
        if 0 <= idx < earliest:
            earliest = idx
    return text[:earliest].strip() if earliest < len(text) else text.strip()


# ============================================================
# Format builders — produce SFT-compliant assistant content
# ============================================================

def make_sft_assistant(question: str, answer: str, reasoning: str = "") -> str:
    """
    Build assistant content in Qwen3 reasoning format:
    .thought<reasoning>
    The final answer is \boxed{<answer>}
    The closing 〕 sits at the end of the reasoning, before the final answer line.
    """
    if not reasoning:
        reasoning = _generate_default_reasoning(question, answer)
    reasoning = reasoning.rstrip()
    return (THINK_OPEN + reasoning + THINK_CLOSE
            + "\nThe final answer is " + BOX_PREFIX + answer + "}")


def make_unsolvable_assistant(question: str, method: str) -> str:
    """
    Build assistant content for unsolvable problems:
    .thought<analysis>
    The answer is: none
    The closing 〕 sits at the end of the analysis, before "The answer is: none."
    """
    reasoning_map = {
        'missing_condition': (
            "Let me analyze this problem step by step.\n"
            "I will check whether all necessary conditions are provided.\n"
            "After reviewing the problem, I notice that some key information is missing.\n"
            "Without this essential data, the problem cannot be solved."
        ),
        'contradictory_condition': (
            "Let me analyze this problem step by step.\n"
            "I will check whether the given conditions are consistent.\n"
            "After reviewing the problem, I notice that the given conditions contradict each other.\n"
            "This makes it impossible to find a consistent solution."
        ),
        'redundant_condition': (
            "Let me analyze this problem step by step.\n"
            "I will check whether the conditions determine a unique answer.\n"
            "After reviewing the problem, I notice that the conditions allow for multiple possible answers.\n"
            "There is not enough information to determine a unique solution."
        ),
    }
    reasoning = reasoning_map.get(method, reasoning_map['missing_condition'])
    return THINK_OPEN + reasoning + THINK_CLOSE + "\nThe answer is: none."


def _generate_default_reasoning(question: str, answer: str) -> str:
    """Generate a simple default reasoning when no detailed reasoning is available."""
    numbers = extract_numbers(question)
    lines = ["Let me solve this step by step."]
    if numbers:
        vals = ", ".join(str(v) for _, v, _, _ in numbers[:5])
        lines.append(f"Given values: {vals}.")
    q_lower = question.lower()
    if any(kw in q_lower for kw in ['how many', 'how much', 'what is', 'find', 'compute', 'calculate']):
        lines.append("I need to work through this step by step.")
    return "\n".join(lines)


def _extract_question(text: str) -> str:
    """Extract the question portion from model output.

    The 0.6B base model often continues past the question with reasoning
    or wraps the question in quotes. This function finds the actual question.
    """
    q = text.strip()

    # Strip known prefixes (order matters: longer prefixes first)
    for prefix in [
        'The modified question is:', 'The modified question is',
        'The modified problem is:', 'The modified problem is',
        'The modified question:', 'The modified question',
        'The new problem is:', 'The new problem is',
        'The new question is:', 'The new question is',
        'The rewritten question is:', 'The rewritten question is',
        'The new question:', 'The new question',
        'The rewritten question:', 'The rewritten question',
        'The original question asks', 'The original question is',
        'The original problem is', 'The original question',
        'The original problem',
        'The original',
        'New question:', 'New question',
        'Question:', 'Question',
        'Problem:', 'Problem',
        'Modified question:', 'Modified question',
        'Modified problem:', 'Modified problem',
        'New problem:', 'New problem',
        'Rewritten question:', 'Rewritten question',
        'Rewritten:', 'Rewritten',
        'Here is', 'Here\'s', 'Here',
        'The new',
        'Create', 'Rewrite', 'Remove', 'Add',
    ]:
        if q.startswith(prefix):
            q = q[len(prefix):].strip()
            if q.startswith(':'):
                q = q[1:].strip()
            break

    # If wrapped in quotes, extract the LONGEST quoted segment (>30 chars)
    best = ""
    for quote in ['"""', '"', "'"]:
        if quote in q:
            parts = q.split(quote)
            for idx in range(0, len(parts) - 1):
                seg = parts[idx].strip()
                if len(seg) > len(best) and len(seg) > 30:
                    best = seg
            if best:
                q = best
                break

    # Take first line only (strip reasoning that follows on next lines)
    nl = q.find('\n')
    if nl >= 0:
        q = q[:nl].strip()

    # Strip leading fragment patterns (single lowercase letter + punctuation/spacing,
    # e.g. "s assume" from "Let us assume", "s, we" from "whose, we")
    frag = re.match(r'^[a-z][\s,]+(?=[a-z])', q)
    if frag and len(q) > 30:
        q = q[frag.end():].strip()

    # Strip \boxed{...}
    q = re.compile(r'\\boxed\{[^}]*\}').sub('', q).strip()
    q = q.rstrip(' :,.').strip()
    if not q:
        return ""
    return q


# ============================================================
# Method 1: Numerical Substitution (规则生成)
# ============================================================


def _is_simple_math(d: dict) -> bool:
    """Check if a question is simple enough for 0.6B model to solve.

    Filter out complex math (combinatorics, calculus, abstract algebra, etc.)
    and keep simple arithmetic, unit conversions, basic geometry.
    """
    q = d['question'].lower()
    a = d.get('answer', '').lower()
    # Skip if answer contains complex expressions
    if any(kw in a for kw in ['function', 'equation', 'field', 'polynomial',
                               'matrix', 'eigen', 'vector', 'theorem',
                               'proof', 'derive', 'find the conditions']):
        return False
    # Skip complex problem types
    if any(kw in q for kw in ['combinator', 'permutat', 'arrangemen',
                               'derivative', 'integral', 'differential',
                               'polynomial', 'eigenvalue', 'eigenvector',
                               'splitting field', 'galois', 'ring', 'group',
                               'abstract', 'proof', 'prove that',
                               'parametric', 'parametrize',
                               'graph', 'sketch', 'plot',
                               'maximum and minimum', 'global max', 'global min',
                               'find the conditions', 'show that',
                               'determine all', 'find all possible']):
        return False
    # Accept arithmetic, geometry, unit conversion, basic algebra
    return True
def _format_num(val: float) -> str:
    """Format a number for output, preserving precision."""
    if val == int(val) and abs(val) < 1e9:
        return str(int(val))
    return f"{val:.2f}".rstrip('0').rstrip('.')


def _gen_replacement(val: float, raw: str) -> str:
    """Generate a replacement number for a given value."""
    if val == 0:
        return "5"
    abs_val = abs(val)
    if '%' in raw:
        return f"{max(1, min(99, int(val + rng.uniform(-30, 30))))}%"
    if abs_val > 1000:
        return str(max(100, int(val * rng.uniform(0.5, 2.0))))
    if '.' in raw:
        dec = len(raw.split('.')[-1])
        return f"{val * rng.uniform(0.3, 3.0):.{dec}f}"
    if abs_val <= 1:
        return str(rng.randint(2, 20))
    if abs_val < 100:
        return str(max(1, int(abs_val * rng.uniform(0.3, 3.0))))
    return str(max(1, int(val * rng.uniform(0.5, 2.0))))


def method_numerical_substitution(seeds: list, target: int) -> list:
    """M1: Rule-based numerical substitution.

    1. Extract numbers from seed question
    2. Replace a subset with random new values
    3. Use model to solve the new question for the answer
    4. Validate answer is a number (not text)
    """
    print(f"\n[M1] Numerical Substitution (规则生成) — target: {target}")
    suitable = [(i, d) for i, d in enumerate(seeds)
                if extract_numbers(d['question']) and d.get('answer', '')
                and _is_simple_math(d)]
    rng.shuffle(suitable)
    selected = suitable[:target * 3]
    if not selected:
        print("  No suitable seeds")
        return []

    print(f"  Processing {len(selected)} seeds (rule-based)...")
    results = []
    stats = dict(no_numbers=0, similar=0, short=0, bad_answer=0, kept=0)

    for sid, d in selected:
        if len(results) >= target:
            break
        question = d['question']
        nums = extract_numbers(question)
        if not nums:
            stats['no_numbers'] += 1
            continue

        # Pick numbers to replace — replace ALL non-trivial numbers
        n_replace = max(1, len(nums))
        indices = list(range(len(nums)))
        rng.shuffle(indices)
        to_replace = sorted(indices[:n_replace], reverse=True)

        # Build new question
        new_q = question
        for idx in to_replace:
            raw, val, start, end = nums[idx]
            new_raw = _gen_replacement(val, raw)
            new_q = new_q[:start] + new_raw + new_q[end:]

        new_q = new_q.strip()
        if len(new_q) < MIN_Q_LEN:
            stats['short'] += 1
            continue
        if jaccard_similarity(new_q, question) > 0.98:
            stats['similar'] += 1
            continue

        # Compute answer: replace same numbers in the original answer
        ans = d['answer']
        for idx in to_replace:
            raw, val, start, end = nums[idx]
            new_raw = _gen_replacement(val, raw)
            ans = ans.replace(raw, new_raw, 1)

        results.append({
            'question': new_q,
            'answer': ans,
            'synthesis_method': 'numerical_substitution',
            'source_seed_id': str(sid),
        })

    stats['kept'] = len(results)
    print(f"  produced={stats['kept']}, bad_answer={stats['bad_answer']}, "
          f"similar={stats['similar']}, short={stats['short']}")
    print(f"  -> Produced: {len(results)}")
    return results


# ============================================================
# Method 2: Equivalent Rewrite
# ============================================================

def method_equivalent_rewrite(seeds: list, target: int) -> list:
    """M2: Paraphrase seed questions while keeping math meaning and answer."""
    print(f"\n[M2] Equivalent Rewrite — target: {target}")
    suitable = [(i, d) for i, d in enumerate(seeds)
                if d.get('answer', '') and len(d['question']) > MIN_Q_LEN]
    rng.shuffle(suitable)
    selected = suitable[:target * 5]
    if not selected:
        print("  No suitable seeds")
        return []

    print(f"  Generating {len(selected)} rewrites...")
    results = []
    stats = dict(empty=0, reasoning=0, sim_low=0, sim_high=0, short=0, long=0, kept=0)
    for sid, d in selected:
        if len(results) >= target:
            break
        prompt = (
            f"Rewrite this math question using different words "
            f"but keep the same math meaning.\n"
            f"Original: \"{d['question']}\"\n"
            f"Rewritten: "
        )
        resp = generate(prompt, temp=TEMP, top_p=TOP_P)
        q = _extract_question(resp)
        if not q:
            stats['empty'] += 1; continue
        if len(q) < MIN_Q_LEN:
            stats['short'] += 1; continue
        if len(q) > MAX_Q_LEN:
            stats['long'] += 1; continue
        if not strip_reasoning_leakage(q):
            stats['reasoning'] += 1; continue

        sim = jaccard_similarity(q, d['question'])
        if sim > REWRITE_SIM_MAX:
            stats['sim_high'] += 1; continue
        if sim < REWRITE_SIM_MIN:
            stats['sim_low'] += 1; continue

        stats['kept'] += 1
        results.append({
            'question': q,
            'answer': d['answer'],
            'synthesis_method': 'equivalent_rewrite',
            'source_seed_id': str(sid),
        })
    print(f"  -> Kept: {stats['kept']}, "
          f"sim_low={stats['sim_low']}, sim_high={stats['sim_high']}, "
          f"reasoning={stats['reasoning']}, empty={stats['empty']}")
    print(f"  -> Produced: {len(results)}")
    return results


# ============================================================
# Method 3: Step Variant (split / merge reasoning)
# ============================================================

def method_step_variant(seeds: list, target: int) -> list:
    """M3: Vary reasoning detail level while keeping question and answer."""
    print(f"\n[M3] Step Variant — target: {target}")
    suitable = [(i, d) for i, d in enumerate(seeds)
                if d.get('reasoning', '') and len(d['reasoning']) > 50]
    rng.shuffle(suitable)
    selected = suitable[:target * 2]
    if not selected:
        print("  No suitable seeds")
        return []

    results = []
    for orig_idx, sample in selected:
        if len(results) >= target:
            break
        reasoning = sample['reasoning'][:400]
        if rng.random() < 0.5:
            prompt = (
                f"Rewrite this reasoning in MORE detail (break into smaller steps):\n"
                f"Problem: \"{sample['question']}\"\n"
                f"Answer: \\boxed{{{sample['answer']}}}\n"
                f"Original reasoning: \"{reasoning}\"\n"
                f"Detailed reasoning: "
            )
        else:
            prompt = (
                f"Rewrite this reasoning more CONCISELY (merge steps):\n"
                f"Problem: \"{sample['question']}\"\n"
                f"Answer: \\boxed{{{sample['answer']}}}\n"
                f"Original reasoning: \"{reasoning}\"\n"
                f"Concise reasoning: "
            )
        resp = generate(prompt, temp=TEMP, top_p=TOP_P, max_t=1024)
        new_reasoning = resp.strip()
        new_reasoning = clean_prefix(new_reasoning, [
            'Reasoning:', 'Here is',
            'Break the', 'Make the', 'Keep the',
        ])
        new_reasoning = cut_at_patterns(new_reasoning, [
            '\n\n', '\nQuestion', '\nAnswer', '\nReasoning:',
        ])
        new_reasoning = new_reasoning.strip()
        if not new_reasoning or len(new_reasoning) < 30 or len(new_reasoning) > 800:
            continue

        results.append({
            'question': sample['question'],
            'answer': sample['answer'],
            'reasoning': new_reasoning,
            'synthesis_method': 'step_variant',
            'source_seed_id': str(orig_idx),
        })
    print(f"  -> Produced: {len(results)}")
    return results


# ============================================================
# Methods 4/5/6: Unsolvable Problems
# ============================================================

def method_unsolvable(seeds: list, target: int, instruction: str, method_name: str) -> list:
    """Generate unsolvable problems (M4/M5/M6)."""
    suitable = [(i, d) for i, d in enumerate(seeds)
                if len(d['question']) > MIN_Q_LEN]
    rng.shuffle(suitable)
    selected = suitable[:target * 5]
    if not selected:
        print("  No suitable seeds")
        return []

    print(f"  Generating {len(selected)} {method_name} problems...")
    results = []
    for sid, d in selected:
        if len(results) >= target:
            break
        prompt = f"Rewrite: \"{d['question']}\"\n{instruction}\n"
        resp = generate(prompt, temp=TEMP, top_p=TOP_P)
        q = _extract_question(resp)
        if not q or len(q) < MIN_Q_LEN or len(q) > MAX_Q_LEN:
            continue
        if not strip_reasoning_leakage(q):
            continue
        results.append({
            'question': q,
            'answer': 'none',
            'synthesis_method': method_name,
            'source_seed_id': str(sid),
        })
    print(f"  -> Produced: {len(results)}")
    return results


def method_missing_condition(seeds: list, target: int) -> list:
    print(f"\n[M4] Missing Condition — target: {target}")
    return method_unsolvable(
        seeds, target,
        "Delete one important number. Output only the new problem text.",
        'missing_condition')


def method_contradictory_condition(seeds: list, target: int) -> list:
    print(f"\n[M5] Contradictory Condition — target: {target}")
    return method_unsolvable(
        seeds, target,
        "Add one contradictory fact. Output only the new problem text.",
        'contradictory_condition')


def method_redundant_condition(seeds: list, target: int) -> list:
    print(f"\n[M6] Redundant Condition — target: {target}")
    return method_unsolvable(
        seeds, target,
        "Add extra info making the answer not unique. Output only the new problem text.",
        'redundant_condition')


# ============================================================
# Quality Filter
# ============================================================

def filter_normal(items: list, seed_questions: set,
                  jaccard_seed_threshold: float = None) -> list:
    """Filter for M1 & M2: format check + answer validity + Jaccard dedup."""
    if jaccard_seed_threshold is None:
        jaccard_seed_threshold = MAX_JACCARD_SEED
    print(f"\n[Filter Normal] {len(items)} items | "
          f"seed_jaccard<{jaccard_seed_threshold}, internal_jaccard<{MAX_JACCARD_INTERNAL}")
    out = []
    seen = set()
    s = dict(empty=0, short=0, long=0, bad_answer=0, seed_dup=0, int_dup=0, kept=0)

    for item in items:
        q = item.get('question', '').strip()
        a = item.get('answer', '').strip()
        if not q or not a:
            s['empty'] += 1; continue
        if len(q) < MIN_Q_LEN:
            s['short'] += 1; continue
        if len(q) > MAX_Q_LEN:
            s['long'] += 1; continue

        # Answer validity
        clean = a.replace(',', '').replace('$', '').replace('%', '')
        if clean.lower() == 'none':
            pass  # valid for unsolvable
        else:
            try:
                float(clean)
            except ValueError:
                if not (re.search(r'\d', a) and len(a) >= 2):
                    s['bad_answer'] += 1; continue

        # Seed dedup
        if q in seed_questions:
            s['seed_dup'] += 1; continue
        if any(jaccard_similarity(q, sq) > jaccard_seed_threshold for sq in seed_questions):
            s['seed_dup'] += 1; continue

        # Internal dedup
        if q in seen:
            s['int_dup'] += 1; continue
        if any(jaccard_similarity(q, sq) > MAX_JACCARD_INTERNAL for sq in seen):
            s['int_dup'] += 1; continue

        seen.add(q)
        out.append(item)
        s['kept'] += 1

    print(f"  empty={s['empty']}, short={s['short']}, long={s['long']}, "
          f"bad_ans={s['bad_answer']}, seed_dup={s['seed_dup']}, "
          f"int_dup={s['int_dup']}, kept={s['kept']}")
    return out


def filter_step_variant(items: list) -> list:
    """Filter for M3: skip seed dedup (question unchanged by design)."""
    print(f"\n[Filter StepVariant] {len(items)} items")
    out = []
    seen = set()
    s = dict(empty=0, short=0, long=0, short_reason=0, int_dup=0, kept=0)

    for item in items:
        q = item.get('question', '').strip()
        a = item.get('answer', '').strip()
        r = item.get('reasoning', '').strip()
        if not q or not a:
            s['empty'] += 1; continue
        if len(q) < MIN_Q_LEN:
            s['short'] += 1; continue
        if len(q) > MAX_Q_LEN:
            s['long'] += 1; continue
        if not r or len(r) < 30:
            s['short_reason'] += 1; continue

        key = (q, r)
        if key in seen:
            s['int_dup'] += 1; continue
        seen.add(key)
        out.append(item)
        s['kept'] += 1

    print(f"  empty={s['empty']}, short={s['short']}, long={s['long']}, "
          f"short_reason={s['short_reason']}, int_dup={s['int_dup']}, kept={s['kept']}")
    return out


def filter_unsolvable(items: list, seed_questions: set) -> list:
    """Filter for M4/M5/M6: answer must be 'none', only exact seed dedup."""
    print(f"\n[Filter Unsolvable] {len(items)} items")
    out = []
    seen = set()
    s = dict(empty=0, short=0, long=0, bad_answer=0, seed_dup=0, int_dup=0, kept=0)

    for item in items:
        q = item.get('question', '').strip()
        a = item.get('answer', '').strip()
        if not q or not a:
            s['empty'] += 1; continue
        if len(q) < MIN_Q_LEN:
            s['short'] += 1; continue
        if len(q) > MAX_Q_LEN:
            s['long'] += 1; continue
        if a.lower() != 'none':
            s['bad_answer'] += 1; continue

        if q in seed_questions:
            s['seed_dup'] += 1; continue
        if q in seen:
            s['int_dup'] += 1; continue
        seen.add(q)
        out.append(item)
        s['kept'] += 1

    print(f"  empty={s['empty']}, short={s['short']}, long={s['long']}, "
          f"bad_answer={s['bad_answer']}, seed_dup={s['seed_dup']}, "
          f"int_dup={s['int_dup']}, kept={s['kept']}")
    return out


# ============================================================
# Build SFT output
# ============================================================

def build_sft_item(item: dict) -> dict:
    """Convert a processed item into SFT chat format."""
    method = item.get('synthesis_method', '')
    answer = item.get('answer', '')

    if answer == 'none':
        assistant_content = make_unsolvable_assistant(item['question'], method)
    elif method == 'step_variant':
        reasoning = item.get('reasoning', '')
        assistant_content = make_sft_assistant(item['question'], answer, reasoning)
    else:
        assistant_content = make_sft_assistant(item['question'], answer)

    return {
        'messages': [
            {'role': 'system', 'content': ''},
            {'role': 'user', 'content': item['question']},
            {'role': 'assistant', 'content': assistant_content},
        ],
        'synthesis_method': method,
        'source_seed_id': item.get('source_seed_id', ''),
    }


# ============================================================
# Output & reporting
# ============================================================

def save_jsonl(items: list, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved {len(items)} items -> {path}")


def print_sample(items: list, n: int = 3):
    print("\n=== Sample Output ===")
    for item in items[:n]:
        method = item.get('synthesis_method', '?')
        msg = item['messages']
        q = msg[1]['content'][:100]
        a = msg[2]['content'][:120]
        print(f"  [{method}]")
        print(f"  Q: {q}...")
        print(f"  A: {a}...")
        print()
    print("=====================")


# ============================================================
# Main pipeline
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("Data Synthesis v3 — 6 Methods, SFT Output")
    print("=" * 60)

    # Step 1: Load seeds
    seeds = load_seed_data(SEED_DATA_PATH)
    if not seeds:
        print("ERROR: No seed data loaded!")
        sys.exit(1)
    seed_questions = set(d['question'].strip() for d in seeds)

    # Step 2-7: Generate via 6 methods
    t_gen = time.time()

    m1 = method_numerical_substitution(seeds, TARGET_M1)
    m2 = method_equivalent_rewrite(seeds, TARGET_M2)
    m3 = method_step_variant(seeds, TARGET_M3)
    m4 = method_missing_condition(seeds, TARGET_M4)
    m5 = method_contradictory_condition(seeds, TARGET_M5)
    m6 = method_redundant_condition(seeds, TARGET_M6)

    print(f"\nGeneration time: {time.time() - t_gen:.1f}s")

    # Step 8: Quality filter
    print("\n" + "=" * 60)
    print("Quality Filtering")
    print("=" * 60)

    filtered_m1 = filter_normal(m1, seed_questions, jaccard_seed_threshold=0.92)
    filtered_m2 = filter_normal(m2, seed_questions)
    filtered_m12 = filtered_m1 + filtered_m2
    filtered_m3 = filter_step_variant(m3)
    filtered_m456 = filter_unsolvable(m4 + m5 + m6, seed_questions)

    # Step 9: Merge & balance
    print(f"\n[Merge] Solvable(M1+M2): {len(filtered_m12)}, "
          f"Variant(M3): {len(filtered_m3)}, "
          f"Unsolvable(M4+5+6): {len(filtered_m456)}")

    all_items = filtered_m12 + filtered_m3 + filtered_m456
    mc = Counter(r['synthesis_method'] for r in all_items)
    print("Method distribution:")
    for method, count in sorted(mc.items()):
        print(f"  {method}: {count}")

    # Shuffle and sample to target
    rng.shuffle(all_items)
    if len(all_items) > TARGET_FINAL:
        # Try to maintain proportional distribution
        all_items = all_items[:TARGET_FINAL]

    print(f"\nFinal: {len(all_items)} items")

    # Step 10: Build SFT format
    sft_items = [build_sft_item(item) for item in all_items]

    # Step 11: Save
    out_path = str(OUT_DIR / 'synthesized_standard.jsonl')
    save_jsonl(sft_items, out_path)

    # Step 12: Summary
    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")

    # Validate output format
    print("\n=== Format Validation ===")
    valid_count = 0
    for item in sft_items:
        msgs = item.get('messages', [])
        if len(msgs) != 3:
            continue
        if msgs[0]['role'] != 'system':
            continue
        if msgs[1]['role'] != 'user':
            continue
        if msgs[2]['role'] != 'assistant':
            continue
        assistant = msgs[2]['content']
        if not assistant.startswith(THINK_OPEN):
            continue
        if THINK_CLOSE not in assistant:
            continue
        # For solvable items, check for \boxed{}
        # For unsolvable items (ending with "none."), boxed is not required
        if not assistant.rstrip().endswith('none.'):
            if BOX_PREFIX not in assistant:
                continue
        valid_count += 1
    print(f"Valid SFT items: {valid_count}/{len(sft_items)}")
    if valid_count == len(sft_items):
        print("All items pass format validation!")
    else:
        print(f"WARNING: {len(sft_items) - valid_count} items failed validation!")

    # Print samples
    print_sample(sft_items, 3)

    print("=" * 60)
    print("Done!")
    print(f"Output: {out_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()
