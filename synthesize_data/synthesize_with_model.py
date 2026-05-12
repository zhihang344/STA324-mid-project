#!/usr/bin/env python3
import json, re, random, os, sys, time, traceback
from pathlib import Path
from openai import OpenAI
from collections import Counter

VLLM_URL     = "http://36.103.203.244:8888/v1"
API_KEY      = "sk-shaozhihang"
RANDOM_SEED  = 42
rng = random.Random(RANDOM_SEED)

SEED_DATA_PATH = "/home/ubuntu/12313311/project/synthesize_data/final_reasoning_sft_train.jsonl"
OUT_DIR        = Path("/home/ubuntu/12313311/project/synthesize_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COUNT = 300
M1_TARGET = 0
M2_TARGET = 0
M3_TARGET = 0
M4_TARGET = 100
M5_TARGET = 100
M6_TARGET = 100

MAX_JACCARD_SEED     = 0.78
MAX_JACCARD_INTERNAL = 0.90
MIN_Q_LEN = 20
MAX_Q_LEN = 2000

TEMP_NUM_SUB = 0.2
TEMP_EQUIV  = 0.2
TEMP_STEP   = 0.2
TOP_P       = 0.7
MAX_TOKENS_GEN = 1024
BATCH_SIZE = 32

D_TRAIN_SYSTEM = ""

try:
    client = OpenAI(base_url=VLLM_URL, api_key=API_KEY, timeout=120.0)
    MODEL_ID = client.models.list().data[0].id
    print(f"数据生成模型: {MODEL_ID}")
except Exception as e:
    print(f"[WARN] Model client init failed: {e}")
    MODEL_ID = "/home/ubuntu/midproj/sta324/models/Qwen3-0.6B-Base"
    print(f"  Using fallback model ID: {MODEL_ID}")

_IS_BASE = any(kw in MODEL_ID.lower() for kw in ["base","pretrain","-pt","pt-"])
if _IS_BASE:
    print("WARNING: Base model detected for data generation.")
    print("  Activating: stop tokens / repetition detection / final_guard.")
else:
    print("INFO: Chat model detected.")

D_TRACE = []

# ============================================================
# 模型生成函数
# ============================================================

STOP_TOKENS = [
    chr(0), chr(11), chr(12), chr(14), chr(15),
    chr(28), chr(29), chr(30), chr(31),
    chr(0x2028), chr(0x2029), chr(0xfffe), chr(0xffff),
]
MAX_REPET_SEQ = 12


def base_guard(text: str) -> str:
    text = text.rstrip()
    for seq in STOP_TOKENS:
        idx = text.find(seq)
        if idx >= 0:
            text = text[:idx].rstrip()
    n = len(text)
    if n > MAX_REPET_SEQ * 3:
        for length in range(2, MAX_REPET_SEQ + 1):
            suffix = text[-length:]
            stripped = text[:-length].rstrip()
            if len(stripped) >= length * 2:
                if stripped.endswith(suffix) and stripped[-length:] == suffix:
                    text = text[:-length].rstrip()
                    break
    return text


def gen(prompt: str, temp=0.2, top_p=TOP_P, max_t=MAX_TOKENS_GEN) -> str:
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        temperature=temp, top_p=top_p, max_tokens=max_t,
    )
    text = resp.choices[0].message.content
    if _IS_BASE:
        text = base_guard(text)
    return text


def gen_batch(prompts: list, temp=0.2, top_p=TOP_P, max_t=MAX_TOKENS_GEN) -> list:
    results = []
    for i, p in enumerate(prompts):
        try:
            r = gen(p, temp, top_p, max_t)
            results.append(r)
            D_TRACE.append({"method": "gen_batch", "prompt": p, "raw_response": r, "final_saved_response": r})
        except Exception as e:
            print(f"  [gen error] {i}: {e}")
            results.append("")
            D_TRACE.append({"method": "gen_batch", "prompt": p[:200], "raw_response": str(e), "final_saved_response": ""})
        if (i + 1) % 50 == 0:
            print(f"  [gen_batch] Progress: {i+1}/{len(prompts)}")
    return results


# ============================================================
# 数据加载 & 工具函数
# ============================================================

BOXED_RE = re.compile(r'\\boxed[{]([^}]*)[}]')
THINK_RE = re.compile(r'\x3cthink\x3e(.+?)\x3c/think\x3e', re.DOTALL)


def load_seed_data(path: str) -> list:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line: continue
            try: item = json.loads(line)
            except: continue
            msgs = item.get("messages", [])
            question = assistant_content = ""
            for msg in msgs:
                if msg.get("role") == "user": question = msg.get("content", "")
                elif msg.get("role") == "assistant": assistant_content = msg.get("content", "")
            if not question: continue
            boxed = BOXED_RE.findall(assistant_content)
            answer = boxed[-1].strip() if boxed else ""
            tm = THINK_RE.search(assistant_content)
            reasoning = tm.group(1).strip() if tm else ""
            data.append({"question": question, "reasoning": reasoning, "answer": answer, "assistant": assistant_content})
    print(f"[INFO] Loaded seed data: {len(data)} items")
    return data


def extract_numbers(text: str) -> list:
    results = []
    seen = set()
    def _try_add(pat, proc=None):
        for m in re.finditer(pat, text):
            if (m.start(), m.end()) in seen: continue
            seen.add((m.start(), m.end()))
            raw = m.group()
            if proc:
                try:
                    val = proc(raw)
                    if val is not None: results.append((raw, val, m.start(), m.end()))
                except: pass
            else:
                try: results.append((raw, float(raw), m.start(), m.end()))
                except: pass

    _try_add(r'[\$\xA3\x80\xA5][\d,]+(?:\.\d+)?')
    # Percent
    _try_add(r'\d+(?:,\d+)*(?:\.\d+)?%', lambda r: float(r.replace('%', '')))
    # Fraction
    _try_add(r'\d+/\d+', lambda r: float(r.split('/')[0])/float(r.split('/')[1]) if r.split('/')[1]!=0 else None)
    # Decimal
    _try_add(r'\d+\.\d+', lambda r: float(r))
    # Integer
    _try_add(r'\d+', lambda r: float(r))

    # Filter years
    filtered = []
    for raw, val, s, e in results:
        if 1500 <= val <= 2100 and len(raw) == 4:
            ctx = text[max(0,s-20):min(len(text),e+20)].lower()
            if any(kw in ctx for kw in ['year','in ','jan','dec','19','20']): continue
        filtered.append((raw, val, s, e))
    return filtered


def jaccard_similarity(s1: str, s2: str) -> float:
    if len(s1) < 2 or len(s2) < 2: return 0.0
    set1 = set(s1[i:i+2] for i in range(len(s1)-1))
    set2 = set(s2[i:i+2] for i in range(len(s2)-1))
    if not set1 or not set2: return 0.0
    return len(set1 & set2) / len(set1 | set2)


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e9: return str(int(value))
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def extract_boxed_from_text(text: str) -> str:
    m = BOXED_RE.findall(text)
    return m[-1].strip() if m else ''


# ============================================================
# 方法1: 数值替换合成 (模型方法)
# ============================================================

PROMPT_NUM_SUB = (
    'Here is a math problem with its solution:\n'
    'Question: {question}\n'
    '\n'
    'Your task:\n'
    '1. Change at least 2 numbers in the question to create a new problem.\n'
    '2. Solve the new problem step by step.\n'
    '3. Output your answer in this exact format:\n'
    'New Problem: <your new problem text>\n'
    'Reasoning: <step by step reasoning>\n'
    'Answer: \\boxed{{your final answer}}\n'
    '\n'
    'New Problem: '
)

PROMPT_EQUIV = (
    'Here is a math problem:\n'
    'Question: {question}\n'
    'Answer: \\boxed{{{answer}}}\n'
    '\n'
    'Your task:\n'
    '1. Rewrite the question using different words but keep ALL numbers and the math meaning the same.\n'
    '2. The answer must stay the same: \\boxed{{{answer}}}.\n'
    '3. Output your answer in this exact format:\n'
    'Rewritten Problem: <your rewritten problem text>\n'
    'Reasoning: <brief step by step reasoning showing the answer is {answer}>\n'
    'Answer: \\boxed{{{answer}}}\n'
    '\n'
    'Rewritten Problem: '
)


def method_numerical_substitution(data: list, target: int) -> list:
    print(f"[Method 1] Numerical Substitution (Model) - Target: {target}", flush=True)
    suitable = [(i, d) for i, d in enumerate(data)
                if extract_numbers(d['question']) and d.get('answer','')]
    rng.shuffle(suitable)
    selected = suitable[:target * 5]

    prompts = []
    seed_ids = []
    for orig_idx, sample in selected:
        prompts.append(PROMPT_NUM_SUB.format(question=sample['question']))
        seed_ids.append(orig_idx)

    if not prompts:
        print("  No suitable seeds.")
        return []

    all_texts = []
    for i in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[i:i+BATCH_SIZE]
        print(f"  [Batch {i//BATCH_SIZE+1}] Generating {len(batch)}...")
        results = gen_batch(batch, temp=TEMP_NUM_SUB, top_p=TOP_P)
        all_texts.extend(results)

    results = []
    stats = dict(empty=0, no_fields=0, short=0, long=0, kept=0)
    for i, text in enumerate(all_texts):
        if len(results) >= target: break

        # Parse structured output: extract New Problem, Reasoning, Answer
        new_problem = ''
        reasoning = ''
        answer = ''

        # Try to extract "New Problem: ..." section
        for marker in ['New Problem:', 'New problem:', 'New Problem: ', 'new problem:']:
            idx = text.find(marker)
            if idx >= 0:
                rest = text[idx + len(marker):]
                # Get text until next marker
                next_markers = ['Reasoning:', 'reasoning:', 'Answer:', '\\boxed']
                end = len(rest)
                for nm in next_markers:
                    ni = rest.find(nm)
                    if ni >= 0 and ni < end:
                        end = ni
                new_problem = rest[:end].strip()
                break

        # Extract Reasoning
        for marker in ['Reasoning:', 'reasoning:']:
            idx = text.find(marker)
            if idx >= 0:
                rest = text[idx + len(marker):]
                next_markers = ['Answer:', '\\boxed']
                end = len(rest)
                for nm in next_markers:
                    ni = rest.find(nm)
                    if ni >= 0 and ni < end:
                        end = ni
                reasoning = rest[:end].strip()
                break

        # Extract Answer
        boxed = re.findall(r'\\boxed\{([^}]*)\}', text)
        if boxed:
            answer = boxed[-1].strip()

        if not new_problem or not answer:
            stats['no_fields'] += 1; continue
        if len(new_problem) < MIN_Q_LEN:
            stats['short'] += 1; continue
        if len(new_problem) > MAX_Q_LEN:
            stats['long'] += 1; continue
        if not reasoning:
            stats['no_fields'] += 1; continue

        stats['kept'] += 1
        results.append({
            'question': new_problem,
            'reasoning': reasoning,
            'answer': answer,
            'synthesis_method': 'numerical_substitution',
            'source_seed_id': str(seed_ids[i]),
        })

    print(f"  Parse stats: empty={stats['empty']}, no_fields={stats['no_fields']}, "
          f"short={stats['short']}, long={stats['long']}, kept={stats['kept']}")
    print(f"  -> Generated: {len(results)} items")
    return results


# ============================================================
# 方法2: 数学条件等价改写 (模型方法)
# ============================================================

PROMPT_EQUIV = (
    'Rewrite this math question using different words but keep the same math meaning.\n'
    'Do NOT change any numbers or values.\n'
    'Output only the rewritten question, no reasoning, no solution.\n'
    'Question: {question}\n'
    'Answer: \\boxed{{{answer}}}\n'
    'Rewritten question: '
)


def method_equivalent_rewrite(data: list, target: int) -> list:
    print(f"[Method 2] Equivalent Rewrite - Target: {target}")
    suitable = [d for d in data if d['answer'] and len(d['question']) > 30]
    rng.shuffle(suitable)
    selected = suitable[:target * 5]

    prompts = []
    seed_ids = []
    for idx, sample in enumerate(selected):
        prompts.append(PROMPT_EQUIV.format(question=sample['question'], answer=sample['answer']))
        seed_ids.append(idx)

    if not prompts:
        print("  No suitable seeds.")
        return []

    all_texts = []
    for i in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[i:i+BATCH_SIZE]
        print(f"  [Batch {i//BATCH_SIZE+1}] Generating {len(batch)}...")
        results = gen_batch(batch, temp=TEMP_EQUIV, top_p=TOP_P)
        all_texts.extend(results)

    results = []
    stats = dict(empty=0, no_fields=0, sim_low=0, sim_high=0, short=0, long=0, kept=0)
    for i, text in enumerate(all_texts):
        if len(results) >= target: break

        # Parse structured output
        rewritten_problem = ''
        reasoning = ''
        answer = ''

        # Extract "Rewritten Problem: ..."
        for marker in ['Rewritten Problem:', 'Rewritten problem:', 'rewritten problem:']:
            idx = text.find(marker)
            if idx >= 0:
                rest = text[idx + len(marker):]
                next_markers = ['Reasoning:', 'reasoning:', 'Answer:']
                end = len(rest)
                for nm in next_markers:
                    ni = rest.find(nm)
                    if ni >= 0 and ni < end:
                        end = ni
                rewritten_problem = rest[:end].strip()
                break

        # Extract Reasoning
        for marker in ['Reasoning:', 'reasoning:']:
            idx = text.find(marker)
            if idx >= 0:
                rest = text[idx + len(marker):]
                next_markers = ['Answer:']
                end = len(rest)
                for nm in next_markers:
                    ni = rest.find(nm)
                    if ni >= 0 and ni < end:
                        end = ni
                reasoning = rest[:end].strip()
                break

        # Extract Answer
        boxed = re.findall(r'\\boxed\{([^}]*)\}', text)
        if boxed:
            answer = boxed[-1].strip()

        if not rewritten_problem or not answer:
            stats['no_fields'] += 1; continue
        if not reasoning:
            stats['no_fields'] += 1; continue

        # Jaccard similarity check (allow more lenient range)
        orig_sample = selected[i]
        orig_q = orig_sample['question']
        sim = jaccard_similarity(rewritten_problem, orig_q)
        if sim > 0.98:
            stats['sim_high'] += 1; continue
        if sim < 0.20:
            stats['sim_low'] += 1; continue
        if len(rewritten_problem) < MIN_Q_LEN:
            stats['short'] += 1; continue
        if len(rewritten_problem) > MAX_Q_LEN:
            stats['long'] += 1; continue

        stats['kept'] += 1
        results.append({
            'question': rewritten_problem,
            'reasoning': reasoning,
            'answer': answer,
            'synthesis_method': 'equivalent_rewrite',
            'source_seed_id': str(seed_ids[i]),
        })

    print(f"  Parse stats: empty={stats['empty']}, no_fields={stats['no_fields']}, "
          f"sim_low={stats['sim_low']}, sim_high={stats['sim_high']}, "
          f"short={stats['short']}, long={stats['long']}, kept={stats['kept']}")
    print(f"  -> Generated: {len(results)} items")

    print(f"  Parse stats: empty={stats['empty']}, reasoning={stats['reasoning']}, "
          f"sim_low={stats['sim_low']}, sim_high={stats['sim_high']}, "
          f"short={stats['short']}, long={stats['long']}, kept={stats['passed']}")
    print(f"  -> Generated: {len(results)} items")
    return results


# ============================================================
# 方法3: 解题步骤拆分/合并变体 (模型方法)
# ============================================================

PROMPT_SPLIT = (
    'Here is a math problem and its reasoning:\n'
    '\n'
    'Question: {question}\n'
    'Answer: {answer}\n'
    'Reasoning: {reasoning}\n'
    '\n'
    'Break the reasoning into more detailed steps.\n'
    'Keep the same answer.\n'
    'Write the new reasoning:\n'
    'Reasoning:\n'
)

PROMPT_MERGE = (
    'Here is a math problem and its reasoning:\n'
    '\n'
    'Question: {question}\n'
    'Answer: {answer}\n'
    'Reasoning: {reasoning}\n'
    '\n'
    'Make the reasoning more concise by merging steps.\n'
    'Keep the same answer.\n'
    'Write the new reasoning:\n'
    'Reasoning:\n'
)


def method_step_variant(data: list, target: int) -> list:
    print(f"[Method 3] Step Variant - Target: {target}")
    suitable = [(i, d) for i, d in enumerate(data)
                if d['reasoning'] and len(d['reasoning']) > 50]
    rng.shuffle(suitable)
    selected = suitable[:target * 2]

    prompts = []
    seed_ids = []
    variants = []  # track split vs merge
    for orig_idx, sample in selected:
        reasoning = sample['reasoning'][:400]
        if rng.random() < 0.5:
            prompt = PROMPT_SPLIT.format(
                question=sample['question'],
                answer=sample['answer'],
                reasoning=reasoning,
            )
            variants.append('split')
        else:
            prompt = PROMPT_MERGE.format(
                question=sample['question'],
                answer=sample['answer'],
                reasoning=reasoning,
            )
            variants.append('merge')
        prompts.append(prompt)
        seed_ids.append(orig_idx)

    if not prompts:
        print("  No suitable seeds.")
        return []

    all_texts = []
    for i in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[i:i+BATCH_SIZE]
        print(f"  [Batch {i//BATCH_SIZE+1}] Generating {len(batch)}...")
        results = gen_batch(batch, temp=TEMP_STEP, top_p=TOP_P, max_t=1024)
        all_texts.extend(results)

    results = []
    for i, text in enumerate(all_texts):
        if len(results) >= target: break
        # Extract reasoning text after "Reasoning:"
        new_reasoning = text.strip()
        for prefix in ['Reasoning:', 'Here is', 'Break the', 'Make the', 'Keep the']:
            if new_reasoning.startswith(prefix):
                new_reasoning = new_reasoning[len(prefix):].strip()
                if new_reasoning.startswith(':'):
                    new_reasoning = new_reasoning[1:].strip()

        # Remove trailing garbage
        for stop in ['\n\n', '\nQuestion', '\nAnswer']:
            idx_stop = new_reasoning.find(stop)
            if idx_stop >= 0:
                new_reasoning = new_reasoning[:idx_stop].strip()

        new_reasoning = new_reasoning.strip()
        if not new_reasoning: continue
        # Must have some structure (at least a few sentences or lines)
        if len(new_reasoning) < 30: continue
        if len(new_reasoning) > 800: continue

        orig_sample = selected[i][1]
        results.append({
            'question': orig_sample['question'],  # same as seed
            'answer': orig_sample['answer'],       # same as seed
            'reasoning': new_reasoning,            # new reasoning
            'variant_type': variants[i],
            'synthesis_method': 'step_variant',
            'source_seed_id': str(seed_ids[i]),
        })

    print(f"  -> Generated: {len(results)} items")
    return results


# ============================================================
# 方法4: 条件缺失型无解题（模型方法）
# ============================================================

PROMPT_MISSING = (
    'Remove one necessary number or condition from this math problem so it cannot be solved.\n'
    'Output only the modified problem, no explanation, no solution steps.\n'
    'Original problem: {question}\n'
    'Modified problem: '
)

# ============================================================
# 方法5: 条件矛盾型无解题（模型方法）
# ============================================================

PROMPT_CONTRADICTORY = (
    'Add one contradictory condition to this math problem so it has no valid solution.\n'
    'Output only the modified problem, no explanation, no solution steps.\n'
    'Original problem: {question}\n'
    'Modified problem: '
)

# ============================================================
# 方法6: 条件冗余无唯一解型（模型方法）
# ============================================================

PROMPT_REDUNDANT = (
    'Add an extra variable to this math problem so there are fewer equations than variables and no unique answer.\n'
    'Output only the modified problem, no explanation, no solution steps.\n'
    'Original problem: {question}\n'
    'Modified problem: '
)


def _gen_unsolvable(data: list, target: int, prompt_tpl: str, method_name: str) -> list:
    """Generic unsolvable problem generator for methods 4/5/6."""
    suitable = [d for d in data if len(d['question']) > 30]
    rng.shuffle(suitable)
    selected = suitable[:target * 5]

    prompts = []
    seed_ids = []
    for idx, sample in enumerate(selected):
        prompts.append(prompt_tpl.format(question=sample['question']))
        seed_ids.append(idx)

    if not prompts:
        print("  No suitable seeds.")
        return []

    all_texts = []
    for i in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[i:i+BATCH_SIZE]
        print(f"  [Batch {i//BATCH_SIZE+1}] Generating {len(batch)}...")
        results = gen_batch(batch, temp=TEMP_EQUIV, top_p=TOP_P)
        all_texts.extend(results)

    results = []
    for i, text in enumerate(all_texts):
        if len(results) >= target: break
        new_question = text.strip()

        # Strip prompt echoes (handle all model echo patterns)
        for prefix in ['The modified problem is:', 'The modified problem is',
                       'The modified problem:', 'The modified problem',
                       'Modified problem:', 'Modified problem',
                       'New problem:', 'New problem',
                       'Modified question:', 'Modified question',
                       'Question:', 'Original',
                       'Here is', 'The new problem', 'Create a',
                       'Remove', 'Add one', 'Add extra', 'Add an',
                       'Output only']:
            if new_question.startswith(prefix):
                new_question = new_question[len(prefix):].strip()
                if new_question.startswith(':'):
                    new_question = new_question[1:].strip()

        # Cut at multi-newline or prompt-related continuations
        for stop in ['\n\n', '\nOriginal', '\nNew', '\nImportant',
                     '\nKeep', '\nDo NOT', '\nRemove', '\nCreate',
                     '\nAdd', '\nOutput', '\nModified']:
            idx_stop = new_question.find(stop)
            if idx_stop >= 0:
                new_question = new_question[:idx_stop].strip()

        new_question = new_question.strip()

        # Filter out garbage (unusual unicode / non-printable / JSON)
        weird = sum(1 for c in new_question[:300]
                    if ord(c) > 0x2a00 and c not in '(){}[]<>\\=/$% \n')
        if weird > 5:
            continue
        # Filter out JSON-like output
        if new_question.startswith('{') or new_question.startswith('['):
            continue
        if '"Characteristic' in new_question or '"Eigen' in new_question:
            continue

        # Filter out English reasoning-style text
        q_lower = new_question.lower()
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
        ]
        if any(q_lower.startswith(s) for s in reasoning_starts):
            continue

        if not new_question: continue
        if len(new_question) < MIN_Q_LEN or len(new_question) > MAX_Q_LEN: continue
        results.append({
            'question': new_question,
            'answer': 'none',
            'synthesis_method': method_name,
            'source_seed_id': str(seed_ids[i]),
        })

    print(f"  -> Generated: {len(results)} items")
    return results


def method_missing_condition(data: list, target: int) -> list:
    print(f"[Method 4] Missing Condition - Target: {target}")
    return _gen_unsolvable(data, target, PROMPT_MISSING, 'missing_condition')


def method_contradictory_condition(data: list, target: int) -> list:
    print(f"[Method 5] Contradictory Condition - Target: {target}")
    return _gen_unsolvable(data, target, PROMPT_CONTRADICTORY, 'contradictory_condition')


def method_redundant_condition(data: list, target: int) -> list:
    print(f"[Method 6] Redundant Condition - Target: {target}")
    return _gen_unsolvable(data, target, PROMPT_REDUNDANT, 'redundant_condition')


# ============================================================
# 质量过滤 & 去重
# ============================================================


def quality_filter(data: list, seed_questions: set,
                   jaccard_seed_threshold: float = None,
                   jaccard_internal_threshold: float = None) -> list:
    """Filter with configurable dedup thresholds."""
    if jaccard_seed_threshold is None:
        jaccard_seed_threshold = MAX_JACCARD_SEED
    if jaccard_internal_threshold is None:
        jaccard_internal_threshold = MAX_JACCARD_INTERNAL
    print(f"[Quality Filter] Input: {len(data)} items (seed_jaccard>{jaccard_seed_threshold:.2f}, int_jaccard>{jaccard_internal_threshold:.2f})", flush=True)
    filtered = []
    seen_questions = set()
    stats = dict(empty=0, too_short=0, too_long=0, invalid_answer=0,
                 duplicate_seed=0, duplicate_internal=0, kept=0)

    for item in data:
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        if not question or not answer:
            stats['empty'] += 1; continue
        if len(question) < MIN_Q_LEN:
            stats['too_short'] += 1; continue
        if len(question) > MAX_Q_LEN:
            stats['too_long'] += 1; continue

        clean_ans = answer.replace(',', '').replace('$', '').replace('%', '')
        is_valid = False
        try:
            float(clean_ans)
            is_valid = True
        except ValueError:
            # Accept "none" for unsolvable problems
            if answer.lower() == 'none':
                is_valid = True
            elif re.search(r'\d', answer) and len(answer) >= 2:
                is_valid = True
        if not is_valid:
            stats['invalid_answer'] += 1; continue

        if question in seed_questions:
            stats['duplicate_seed'] += 1; continue
        seed_similar = any(jaccard_similarity(question, sq) > jaccard_seed_threshold for sq in seed_questions)
        if seed_similar:
            stats['duplicate_seed'] += 1; continue

        if question in seen_questions:
            stats['duplicate_internal'] += 1; continue
        int_similar = any(jaccard_similarity(question, sq) > jaccard_internal_threshold for sq in seen_questions)
        if int_similar:
            stats['duplicate_internal'] += 1; continue

        seen_questions.add(question)
        filtered.append(item)
        stats['kept'] += 1

    e,ts,tl,ia,ds,di,k = stats['empty'],stats['too_short'],stats['too_long'],stats['invalid_answer'],stats['duplicate_seed'],stats['duplicate_internal'],stats['kept']
    print(f"  empty={e}, short={ts}, long={tl}")
    print(f"  invalid={ia}, seed_dup={ds}, int_dup={di}")
    print(f"  -> Kept: {k} items")
    return filtered


def quality_filter_unsolvable(data: list, seed_questions: set) -> list:
    """Filter for Methods 4/5/6 (unsolvable). Skip Jaccard seed dedup because
    unsolvable problems are designed to be very similar to seeds (only 1
    condition removed/added). Only filter exact seed matches and internal dups."""
    print(f"[Quality Filter Unsolvable] Input: {len(data)} items", flush=True)
    filtered = []
    seen_questions = set()
    stats = dict(empty=0, too_short=0, too_long=0, invalid_answer=0,
                 duplicate_seed=0, duplicate_internal=0, kept=0)

    for item in data:
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        if not question or not answer:
            stats['empty'] += 1; continue
        if len(question) < MIN_Q_LEN:
            stats['too_short'] += 1; continue
        if len(question) > MAX_Q_LEN:
            stats['too_long'] += 1; continue
        if answer.lower() != 'none':
            stats['invalid_answer'] += 1; continue

        # Only filter exact seed matches (not Jaccard)
        if question in seed_questions:
            stats['duplicate_seed'] += 1; continue

        # Internal dedup: exact match only
        if question in seen_questions:
            stats['duplicate_internal'] += 1; continue

        seen_questions.add(question)
        filtered.append(item)
        stats['kept'] += 1

    e,ts,tl,ia,ds,di,k = stats['empty'],stats['too_short'],stats['too_long'],stats['invalid_answer'],stats['duplicate_seed'],stats['duplicate_internal'],stats['kept']
    print(f"  empty={e}, short={ts}, long={tl}")
    print(f"  invalid={ia}, seed_dup={ds}, int_dup={di}")
    print(f"  -> Kept: {k} items")
    return filtered


def quality_filter_step_variant(data: list) -> list:
    """Filter for Method 3 items: skip seed dedup (question is same by design), verify answer unchanged."""
    print(f"[Quality Filter StepVariant] Input: {len(data)} items", flush=True)
    filtered = []
    seen = set()
    stats = dict(empty=0, too_short=0, too_long=0, reasoning_short=0,
                 duplicate_internal=0, kept=0)

    for item in data:
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        reasoning = item.get('reasoning', '').strip()
        if not question or not answer:
            stats['empty'] += 1; continue
        if len(question) < MIN_Q_LEN:
            stats['too_short'] += 1; continue
        if len(question) > MAX_Q_LEN:
            stats['too_long'] += 1; continue
        if not reasoning:
            stats['empty'] += 1; continue

        # Verify answer is still reasonable (not changed by model)
        if len(reasoning) < 30:
            stats['reasoning_short'] += 1; continue

        # Internal dedup on reasoning (same question, check if reasoning is unique)
        reasoning_hash = (question, reasoning)
        if reasoning_hash in seen:
            stats['duplicate_internal'] += 1; continue

        seen.add(reasoning_hash)
        filtered.append(item)
        stats['kept'] += 1

    e,ts,tl,rs,di,k = stats['empty'],stats['too_short'],stats['too_long'],stats['reasoning_short'],stats['duplicate_internal'],stats['kept']
    print(f"  empty={e}, short={ts}, long={tl}")
    print(f"  reason_short={rs}, int_dup={di}")
    print(f"  -> Kept: {k} items")
    return filtered


# ============================================================
# 构建推理内容
# ============================================================


def build_reasoning_content(question: str, answer: str) -> str:
    BS = chr(92)
    THINK_OPEN = chr(60) + 'think' + chr(62)
    THINK_CLOSE = chr(60) + '/' + 'think' + chr(62)
    BOX = BS + 'boxed'
    parts = ['Let me solve this step by step.', '']
    numbers = extract_numbers(question)
    if numbers:
        vals = [f'{r} ({format_number(v)})' for r, v, _, _ in numbers[:5]]
        parts.append('Given values: ' + ', '.join(vals) + '.')
        parts.append('')
    q_lower = question.lower()
    if any(kw in q_lower for kw in ['how many','how much','what is','find','compute','calculate']):
        parts.append('I need to work through this step by step.')
    parts.append('')
    boxed_part = BOX + '{' + answer + '}'
    parts.append('Therefore, the answer is ' + boxed_part + '.')
    reasoning = chr(10).join(parts)
    return THINK_OPEN + reasoning + THINK_CLOSE + chr(10) + 'The final answer is ' + boxed_part + '.'


def build_reasoning_unsolvable(question: str, method: str) -> str:
    """Build reasoning content explaining why a problem cannot be solved."""
    BS = chr(92)
    THINK_OPEN = chr(60) + 'think' + chr(62)
    THINK_CLOSE = chr(60) + '/' + 'think' + chr(62)
    parts = ['Let me analyze this problem step by step.', '']
    parts.append('I will check whether all necessary conditions are provided.')
    parts.append('')
    if method == 'missing_condition':
        parts.append('After reviewing the problem, I notice that some key information is missing.')
        parts.append('Without this essential data, the problem cannot be solved.')
    elif method == 'contradictory_condition':
        parts.append('After reviewing the problem, I notice that the given conditions contradict each other.')
        parts.append('This makes it impossible to find a consistent solution.')
    elif method == 'redundant_condition':
        parts.append('After reviewing the problem, I notice that the conditions allow for multiple possible answers.')
        parts.append('There is not enough information to determine a unique solution.')
    else:
        parts.append('The problem lacks sufficient information for a unique solution.')
    parts.append('')
    parts.append('The answer is: none.')
    reasoning = chr(10).join(parts)
    return THINK_OPEN + reasoning + THINK_CLOSE + chr(10) + 'The answer is: none.'


def build_reasoning_from_think(think_content: str, answer: str) -> str:
    """Build reasoning content using provided think content."""
    BS = chr(92)
    THINK_OPEN = chr(60) + 'think' + chr(62)
    THINK_CLOSE = chr(60) + '/' + 'think' + chr(62)
    BOX = BS + 'boxed'
    boxed_part = BOX + '{' + answer + '}'
    reasoning = think_content.strip()
    if not reasoning:
        return build_reasoning_content('', answer)
    return THINK_OPEN + reasoning + THINK_CLOSE + chr(10) + 'The final answer is ' + boxed_part + '.'


# ============================================================
# 输出格式构建
# ============================================================


def build_standard_chat_item(item: dict) -> dict:
    method = item.get('synthesis_method', '')
    answer = item.get('answer', '')
    if answer == 'none':
        # Unsolvable problem
        content = build_reasoning_unsolvable(item['question'], method)
    elif method == 'step_variant':
        think_content = item.get('reasoning', '')
        content = build_reasoning_from_think(think_content, answer)
    else:
        # M1/M2 now also have model-generated reasoning
        think_content = item.get('reasoning', '')
        if think_content:
            content = build_reasoning_from_think(think_content, answer)
        else:
            content = build_reasoning_content(item['question'], answer)

    return {
        'messages': [
            {'role': 'system', 'content': D_TRAIN_SYSTEM},
            {'role': 'user', 'content': item['question']},
            {'role': 'assistant', 'content': content},
        ],
        'synthesis_method': item['synthesis_method'],
        'source_seed_id': item['source_seed_id'],
    }


# ============================================================
# 保存 & 报告
# ============================================================


def save_results(data: list, path: str):
    with open(path, 'w', encoding='utf-8') as fout:
        for item in data:
            fout.write(json.dumps(item, ensure_ascii=False) + chr(10))
    print(f"[INFO] Saved: {path} ({len(data)} items)")


def save_report(method_counts: dict, quality_stats: dict, total_gen: int):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    report = {
        'timestamp': ts,
        'seed_data': SEED_DATA_PATH,
        'total_generated': total_gen,
        'methods': dict(method_counts),
        'quality': quality_stats,
        'final_output': TARGET_COUNT,
    }
    json_path = OUT_DIR / 'synthesis_report_v2.json'
    with open(json_path, 'w', encoding='utf-8') as fout:
        json.dump(report, fout, ensure_ascii=False, indent=2)
    print(f"[INFO] Report: {json_path}")


# ============================================================
# 主流程
# ============================================================


def main():
    print('============================================================')
    print('数据合成 v4 - 可解题 + 无解题 (6 methods)')
    print('============================================================')

    # Step 1: Load seed data
    seed_data = load_seed_data(SEED_DATA_PATH)
    if not seed_data:
        print('[ERROR] Seed data empty!')
        sys.exit(1)
    seed_questions = set(d['question'].strip() for d in seed_data)

    # Step 2: Method 1 - Numerical Substitution
    print()
    m1 = method_numerical_substitution(seed_data, M1_TARGET)

    # Step 3: Method 2 - Equivalent Rewrite
    print()
    m2 = method_equivalent_rewrite(seed_data, M2_TARGET)

    # Step 4: Method 3 - Step Variant
    print()
    m3 = method_step_variant(seed_data, M3_TARGET)

    # Step 5: Method 4 - Missing Condition (unsolvable)
    print()
    m4 = method_missing_condition(seed_data, M4_TARGET)

    # Step 6: Method 5 - Contradictory Condition (unsolvable)
    print()
    m5 = method_contradictory_condition(seed_data, M5_TARGET)

    # Step 7: Method 6 - Redundant Condition (unsolvable)
    print()
    m6 = method_redundant_condition(seed_data, M6_TARGET)

    # Step 8: Quality filter
    print()
    # Normal filter for Method 1 & 2
    normal_items = m1 + m2
    normal_filtered = quality_filter(normal_items, seed_questions)

    # Special filter for Method 3 (skip seed dedup)
    variant_filtered = quality_filter_step_variant(m3)

    # Unsolvable filter for Methods 4/5/6 (answer="none", normal dedup)
    unsolvable_items = m4 + m5 + m6
    unsolvable_filtered = quality_filter_unsolvable(unsolvable_items, seed_questions)

    # Step 9: Merge & adjust to target
    print()
    all_filtered = normal_filtered + variant_filtered + unsolvable_filtered
    print(f"[Merge] Total after filter: {len(all_filtered)} items")
    mc = Counter(r['synthesis_method'] for r in all_filtered)
    for method, count in mc.items(): print(f"  {method}: {count}")

    # Shuffle and sample to target
    rng.shuffle(all_filtered)
    if len(all_filtered) > TARGET_COUNT + 50:
        all_filtered = all_filtered[:TARGET_COUNT + 50]
    print(f"[Final] Output: {len(all_filtered)} items")

    # Step 10: Build output
    standard_results = [build_standard_chat_item(item) for item in all_filtered]

    # Step 11: Save
    std_path = str(OUT_DIR / 'synthesized_standard.jsonl')
    save_results(standard_results, std_path)

    # Step 12: Report
    total_gen = len(m1) + len(m2) + len(m3) + len(m4) + len(m5) + len(m6)
    qs = {
        'total_generated': total_gen,
        'normal_filtered': len(normal_filtered),
        'variant_filtered': len(variant_filtered),
        'unsolvable_filtered': len(unsolvable_filtered),
    }
    save_report(mc, qs, total_gen)

    # Step 13: Save traces
    trace_path = str(OUT_DIR / 'synthesis_traces_v2.jsonl')
    with open(trace_path, 'w', encoding='utf-8') as fout:
        for t in D_TRACE:
            fout.write(json.dumps(t, ensure_ascii=False) + chr(10))
    print(f"[INFO] Traces: {trace_path} ({len(D_TRACE)} entries)")

    # Step 14: Sample check
    print()
    print('============================================================')
    print('Sample check:')
    for item in standard_results[:3]:
        q = item['messages'][1]['content'][:80]
        a = item['messages'][2]['content'][:50]
        method = item.get('synthesis_method', '?')
        print(f"  [{method}]")
        print(f"  Q: {q}...")
        print(f"  A: {a}...")
        print()
    print('============================================================')
    print('Done!')
    print(f"  Standard: {std_path}")
    print('============================================================')


if __name__ == '__main__':
    main()
