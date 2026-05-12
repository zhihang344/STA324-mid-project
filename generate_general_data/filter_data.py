#!/usr/bin/env python3
"""Filter 100k generated samples → ~714 high-quality QA pairs.

Heuristic scoring: score all answers per question, pick the best one.
Output: filtered_data/sft_filtered.jsonl
"""
import json
import re
from pathlib import Path
from collections import defaultdict

INPUT_FILE = Path("generated_data/sft_data.jsonl")
OUTPUT_FILE = Path("filtered_data/sft_filtered.jsonl")

GARBAGE_PATTERNS = [
    r'[^\x00-\x7F]{5,}',
    r'&#\d+;',
    r'\x00|\x01|\x02|\x03',
]

FACTUAL_ERROR_PATTERNS = [
    r'Christopher Columbus.*printing press',
    r'atomic number.*\b20\b',
    r'atomic number.*\b6\b',
    r'Titanic.*Norwegian',
    r'smallest state.*Utah',
    r'smallest country.*Antarctica',
    r'encryption.*easily decode without',
    r'hot air balloon.*helium',
    r'blue.*sky.*reflection',
    r'pound of lead.*weigh.*pound of feather',
    r'pound of feather.*weigh.*pound of lead',
]


def score_answer(question: str, answer: str) -> dict:
    cleaned = answer.strip()
    scores = {}

    # 1. Length score (0-10)
    alen = len(cleaned)
    if alen < 50:
        scores['length'] = 0
    elif alen < 120:
        scores['length'] = 2
    elif alen < 300:
        scores['length'] = 5
    elif alen < 600:
        scores['length'] = 10
    elif alen < 1000:
        scores['length'] = 8
    elif alen < 1500:
        scores['length'] = 5
    else:
        scores['length'] = max(0, 5 - (alen - 1500) // 500)

    # 2. Repetition penalty
    parts = [p.strip().lower() for p in cleaned.split('.') if len(p.strip()) > 30]
    if len(parts) > 1:
        unique_parts = len(set(parts))
        scores['repetition'] = max(0, 10 - int((1 - unique_parts / len(parts)) * 10))
    else:
        scores['repetition'] = 8

    # 3. Garbage patterns
    has_garbage = False
    for pat in GARBAGE_PATTERNS:
        if re.search(pat, cleaned):
            has_garbage = True
            break
    if sum(1 for c in cleaned if ord(c) > 0x1F00) > 3:
        has_garbage = True
    scores['no_garbage'] = 0 if has_garbage else 10

    # 4. Garbage suffix
    garbage_suffixes = [
        r'(?:assistance|assistant|user|instruction|response|request|thinking)[\s:]*$',
        r'(?:helpful|help you|question|answer|problem|solution)[\s:]*$',
        r'[A-Z][a-z]+\s*[A-Z][a-z]+\s*$',
    ]
    has_bad_suffix = any(re.search(p, cleaned, re.IGNORECASE) for p in garbage_suffixes)
    scores['no_bad_suffix'] = 0 if has_bad_suffix else 10

    # 5. Truncation
    truncated = False
    if cleaned and cleaned[-1] not in '.!?)]}\n' and not cleaned.endswith('>'):
        last_word = cleaned.split()[-1] if cleaned.split() else ''
        if last_word and len(last_word) < 4:
            truncated = True
    if re.search(r'\*\*?$', cleaned) or re.search(r'`$', cleaned):
        truncated = True
    if re.search(r'<[^>]{0,5}$', cleaned):
        truncated = True
    scores['not_truncated'] = 0 if truncated else 10

    # 6. Factual errors
    has_error = False
    for pat in FACTUAL_ERROR_PATTERNS:
        if re.search(pat, cleaned, re.IGNORECASE):
            has_error = True
            break
    boxed_count = len(re.findall(r'\\boxed\{', cleaned))
    if boxed_count > 1:
        has_error = True
    scores['no_fact_error'] = 0 if has_error else 10

    # 7. Completeness signals
    completeness_indicators = [
        (r'\bbecause\b', 2), (r'\btherefore\b', 1), (r'\bthis\s+is\s+why\b', 1),
        (r'\bsince\b', 1), (r'\bfor\s+example\b', 2), (r'\bsuch\s+as\b', 1),
        (r'\badditionally\b', 1), (r'\bhowever\b', 1),
        (r'[,;.!?].*[,;.!?]', 2), (r'\d+%', 1), (r'\b\d+\b', 1),
        (r'\d+\s*(?:degrees?|°|celsius|fahrenheit|km|mph|meters?)', 2),
    ]
    comp_score = 0
    for pat, pts in completeness_indicators:
        if re.search(pat, cleaned, re.IGNORECASE):
            comp_score += pts
    scores['completeness'] = min(10, comp_score)

    # 8. Relevance
    q_words = set(w.lower() for w in re.findall(r'\b\w{3,}\b', question)
                  if w.lower() not in ('how', 'what', 'why', 'when', 'where', 'who',
                                        'which', 'does', 'is', 'are', 'was', 'were',
                                        'the', 'and', 'for', 'not', 'you', 'all'))
    a_words = set(w.lower() for w in re.findall(r'\b\w{3,}\b', cleaned))
    overlap = len(q_words & a_words) / max(len(q_words), 1) if q_words else 0.5
    scores['relevance'] = min(10, int(overlap * 15))

    weights = {
        'length': 1.0, 'repetition': 1.5, 'no_garbage': 2.0,
        'no_bad_suffix': 1.0, 'not_truncated': 1.5, 'no_fact_error': 2.0,
        'completeness': 1.0, 'relevance': 1.0,
    }
    total = sum(scores[k] * weights[k] for k in scores)
    max_total = sum(10 * v for v in weights.values())
    scores['total'] = round(total / max_total * 100, 1)

    return scores


def main():
    print("=== Loading and scoring all samples ===")

    samples_by_question = defaultdict(list)
    total = 0
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            q = d["messages"][1]["content"]
            a = d["messages"][2]["content"]
            samples_by_question[q].append({"sample": d, "answer": a})
            total += 1
            if (i + 1) % 20000 == 0:
                print(f"  Loaded {i+1}/{total}...")

    print(f"Loaded {total} samples, {len(samples_by_question)} unique questions")
    print("Scoring answers...")

    qualified = {}
    for q, candidates in samples_by_question.items():
        scored = []
        for c in candidates:
            sc = score_answer(q, c["answer"])
            scored.append((sc["total"], sc, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Pick top candidate if score >= 30
        if scored and scored[0][0] >= 30:
            qualified[q] = scored[0]

    all_scores = [v[0] for v in qualified.values()]
    print(f"\nScores: min={min(all_scores):.1f}, max={max(all_scores):.1f}, "
          f"avg={sum(all_scores)/len(all_scores):.1f}")

    # Save
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for q, (sc, _, c) in qualified.items():
            f.write(json.dumps(c["sample"], ensure_ascii=False) + "\n")

    print(f"\n=== Results ===")
    print(f"Input:  {total} samples ({len(samples_by_question)} questions)")
    print(f"Output: {len(qualified)} high-quality samples → {OUTPUT_FILE}")

    # Quality check
    print(f"\nSample quality check (first 5):")
    for i, (q, (sc, _, c)) in enumerate(list(qualified.items())[:5]):
        a = c["answer"]
        print(f"  Q: {q[:60]} | Score: {sc} | Len: {len(a)}")


if __name__ == "__main__":
    main()
