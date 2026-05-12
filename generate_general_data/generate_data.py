#!/usr/bin/env python3
"""
Generate 100K instruction-tuning samples using Qwen3-0.6B-Base via vLLM API.
Few-shot prompt + async batch generation + quality filtering + deduplication.
Resumable: re-running picks up from existing output file.

Generates general QA data (non-math) in final_reasoning_sft format:
  {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "
}
"""

import asyncio
import json
import logging
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
VLLM_URL      = "http://36.103.236.228:8888/v1"
API_KEY       = "sk-shaozhihang"
RANDOM_SEED   = 42
rng           = random.Random(RANDOM_SEED)

MODEL_PATH    = "/home/ubuntu/sta324/models/Qwen3-0.6B-Base/"

OUT           = Path("generated_data")
OUT.mkdir(parents=True, exist_ok=True)
OUT_FILE      = OUT / "sft_data.jsonl"

TARGET_SAMPLES     = 100_000
BATCH_SIZE         = 64       # concurrent requests per batch
MAX_TOTAL_ATTEMPTS = 600_000  # safety cap on generation attempts
MAX_CONCURRENT     = 32       # max simultaneous API calls

# Qwen3 special token IDs
EOT_ID   = 151643   # </s>
EOT_ID2  = 151645   # </assistant>

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gen")

# ---------------------------------------------------------------------------
# Init client & tokenizer
# ---------------------------------------------------------------------------
client = AsyncOpenAI(base_url=VLLM_URL, api_key=API_KEY, timeout=300.0)

tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# Load thinking tokens from tokenizer
# NOTE: These are regular text tokens, not special tokens in Qwen3-0.6B-Base.
# They get tokenized into sub-word tokens by the tokenizer.
THINK_START = ""
THINK_END   = ""

for key, val in tok.special_tokens_map.items():
    if "think" in key.lower() or "begin" in key.lower() or "end" in key.lower():
        log.info("Tokenizer special token: %s = %r", key, val)

# Check if tokenizer has these as special tokens
for start_tok, end_tok in [
    ("<|begin_of_think|>", "<|end_of_think|>"),
]:
    tid_s = tok.convert_tokens_to_ids(start_tok)
    if tid_s and tid_s > 0:
        THINK_START = start_tok
        THINK_END = end_tok
        log.info("Found thinking tokens via tokenizer lookup")
        break

# Fallback: these are regular text tokens, not special tokens
if not THINK_START:
    BT = chr(60) + chr(124)   # <|
    ET = chr(124) + chr(62)   # |>
    THINK_START = BT + "begin_of_think" + ET
    THINK_END   = BT + "end_of_think" + ET
    log.info("Using hardcoded thinking tokens (regular text)")

log.info("Thinking tokens: START=%r END=%r", THINK_START, THINK_END)
log.info("Model: %s", MODEL_PATH)

# ---------------------------------------------------------------------------
# Few-shot examples (all non-math, diverse topics)
# Format: (question, reasoning, final_answer_key)
# THINK_START/THINK_END are injected at runtime.
# ---------------------------------------------------------------------------
FS_RAW = [
    ("Why does a straw look bent in a glass of water?",
     "Light travels at different speeds through different materials. In water, light moves slower than in air. When light passes from water into air at an angle, it bends at the boundary - this is called refraction. Your eye traces the light rays back in a straight line, so the underwater portion of the straw appears shifted relative to the part above water.",
     "light refraction"),

    ("Why do leaves change color in autumn?",
     "During growing season, leaves are green because of chlorophyll, the pigment that helps plants photosynthesize. As days shorten and temperatures cool in autumn, trees stop producing chlorophyll. Without the green chlorophyll, other pigments that were present all along become visible: carotenoids produce yellow and orange colors, while anthocyanins create red and purple hues.",
     "chlorophyll breaks down, revealing other pigments"),

    ("Why does milk spill over when boiled?",
     "When milk is heated, the water content begins to evaporate and form steam bubbles. Milk also contains proteins (casein and whey) and fats that form a thin layer or skin on the surface as it heats up. This skin traps the steam bubbles underneath it, causing them to accumulate. Once enough pressure builds up, the trapped steam pushes through the skin suddenly.",
     "protein skin traps steam bubbles"),

    ("How does Wi-Fi work?",
     "Wi-Fi uses radio waves to transmit data between your device and a wireless router. Your device has a wireless network adapter that converts digital data into radio signals, which are sent through an antenna. The router receives these signals and connects to the internet through a wired Ethernet connection. Most Wi-Fi operates on 2.4 GHz or 5 GHz frequency bands.",
     "radio waves transmit data between device and router"),

    ("Why do flamingos stand on one leg?",
     "Flamingos stand on one leg primarily to conserve body heat. Water is usually colder than their body temperature, and by tucking one leg up against their insulated body (covered in feathers), they reduce the surface area exposed to cold water. Research has also shown this is a passive, energy-efficient posture because flamingos can mechanically lock their leg joints.",
     "to conserve body heat"),

    ("Why did the Roman Empire fall?",
     "The fall of the Western Roman Empire was caused by multiple interconnected factors over centuries. Key factors include: military overextension (the empire was too vast to defend), economic decline (heavy taxation, inflation, reliance on slave labor), political instability (frequent civil wars), and barbarian invasions (Goths, Vandals, Huns pressing on borders). The traditional date is 476 CE.",
     "military, economic, political, and invasion pressures"),

    ("Why do we get hiccups?",
     "Hiccups occur when the diaphragm (the muscle below your lungs that helps you breathe) contracts involuntarily. This sudden contraction causes you to quickly inhale, and the vocal cords snap shut at the same time, creating the characteristic hiccup sound. Common triggers include eating too quickly, drinking carbonated beverages, and sudden excitement or stress.",
     "involuntary diaphragm spasm"),

    ("If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies?",
     "This is a classic syllogism. If all Bloops are Razzies (meaning Bloop is a subset of Razzie), and all Razzies are Lazzies (meaning Razzie is a subset of Lazzie), then by transitivity, all Bloops must be Lazzies. Think of it like nested groups: if every Bloop belongs in the Razzie circle, and every Razzie belongs in the Lazzie circle, then every Bloop must also be inside the Lazzie circle.",
     "yes, by transitivity"),

    ("Why does rust form on iron?",
     "Rust forms through a chemical reaction called oxidation. When iron is exposed to oxygen and moisture (water or humid air), the iron atoms react with oxygen atoms to form iron oxide, commonly known as rust. The water acts as a catalyst, speeding up the reaction. This process is accelerated in salty conditions because salt water conducts electricity better.",
     "iron reacts with oxygen in the presence of moisture"),

    ("Why is the ocean salty?",
     "Ocean salt comes primarily from two sources: rocks on land and underwater volcanic activity. Rainwater (slightly acidic from dissolved CO2) erodes rocks on land, releasing mineral ions including sodium and chloride. Rivers carry these dissolved minerals to the ocean. Over millions of years, the concentration has built up. Water evaporates from the ocean surface, but the salt remains.",
     "minerals from rocks and underwater volcanoes carried by rivers"),

    ("Why do we dream?",
     "There are several theories about why we dream. The most widely accepted include: 1) Memory consolidation - the brain processes and organizes memories from the day. 2) Emotional processing - dreams help us work through emotional experiences in a safe mental environment. 3) Problem solving - the brain makes creative connections during sleep. 4) Neural activation - random neural firing during REM sleep that the brain tries to make sense of.",
     "memory consolidation and emotional processing"),

    ("How can you tell if an egg is still fresh?",
     "The water test is the most reliable method. Fill a bowl with water and gently place the egg inside. A very fresh egg will sink and lie flat on its side. An older but still edible egg will sink but stand upright on one end. A spoiled egg will float to the surface and should be discarded. This works because as eggs age, the air pocket inside grows larger as moisture evaporates through the porous shell.",
     "the water float test"),

    ("How does photosynthesis work?",
     "Photosynthesis is how plants convert sunlight into chemical energy (food). Plants use chlorophyll, a green pigment in their chloroplasts, to capture light energy from the sun. This energy powers a chemical reaction that combines carbon dioxide (from the air) and water (from the soil) to produce glucose (sugar) and oxygen. The oxygen is released as a byproduct.",
     "plants convert sunlight, CO2, and water into glucose and oxygen"),

    ("How does a touchscreen detect your finger?",
     "Most modern touchscreens use capacitive sensing. The screen has a transparent grid of tiny electrodes that create a uniform electrical field across the surface. Your body conducts electricity, so when your finger touches the screen, it disrupts the electrical field at that specific point. The screen's controller detects exactly where the field was disrupted and translates that into a touch coordinate.",
     "capacitive sensing detects body's electrical conductivity"),

    ("How do bats navigate in the dark?",
     "Bats use a system called echolocation to navigate and hunt in complete darkness. They emit high-frequency sound waves (usually above human hearing range) through their mouth or nose. These sound waves travel outward and bounce off objects in the environment. The echoes return to the bat's highly sensitive ears, and the bat's brain processes the timing, intensity, and frequency changes of the returning echoes.",
     "echolocation using sound waves and echoes"),

    ("Why does honey never spoil?",
     "Honey's remarkable shelf stability comes from several factors. First, honey has very low water content, which prevents microorganisms from growing. Second, honey is acidic (pH around 3.9), creating an environment where bacteria cannot survive. Third, bees add an enzyme called glucose oxidase during honey production, which slowly produces small amounts of hydrogen peroxide, a natural antibacterial agent.",
     "low water content, acidity, and natural antibacterial enzymes"),

    ("Why do we see different phases of the moon?",
     "Moon phases are caused by the moon's orbit around Earth. The moon doesn't produce its own light; we see reflected sunlight. As the moon orbits Earth (taking about 29.5 days for a complete cycle), the angle between the Earth, moon, and Sun changes. This changes how much of the moon's sunlit side we can see from Earth. When the moon is between Earth and the Sun, we see the dark side (new moon).",
     "moon's orbit changes how much sunlit side we see"),

    ("Why does your stomach growl when hungry?",
     "Stomach growling is caused by the movement of food, liquid, and gas through your digestive tract. Your digestive system is always in motion, contracting muscles to mix and move contents along. When your stomach is empty, there's nothing to muffle these sounds, so they become louder. Additionally, an empty stomach triggers a migrating motor complex - a series of strong contractions that produce louder growling sounds.",
     "empty stomach amplifies digestive tract sounds"),

    ("What causes rainbows?",
     "Rainbows form when sunlight interacts with water droplets in the atmosphere. Three optical processes are involved: refraction, reflection, and dispersion. First, sunlight enters a water droplet and refracts (bends) because light travels slower in water than air. Inside the droplet, the light reflects off the back surface. As it exits, it refracts again. White light is dispersed into component colors because each color bends at a different angle.",
     "sunlight refracts, reflects, and disperses through water droplets"),

    ("How do noise-canceling headphones work?",
     "Noise-canceling headphones use active noise control. They have built-in microphones that detect ambient environmental noise. The headphones' electronics then create an opposite sound wave - exactly matching the noise but inverted (180 degrees out of phase). When the original noise and the anti-noise combine, they cancel each other out through destructive interference.",
     "anti-phase sound waves cancel ambient noise through destructive interference"),

    ("What causes earthquakes?",
     "Earthquakes are caused by the sudden release of built-up stress along faults in the Earth's crust. The Earth's outer shell is divided into tectonic plates that are constantly but slowly moving. When these plates interact at their boundaries, friction can cause them to get stuck while stress continues building up. Eventually, the stress overcomes the friction, and the rocks suddenly slip along the fault line, releasing enormous energy as seismic waves.",
     "sudden release of built-up stress along geological faults"),
]

# Build the actual FS list by injecting thinking tokens into answers
def _build_answer(reasoning: str, key: str) -> str:
    """Build an assistant answer with thinking tokens and boxed key."""
    return "\n" + reasoning + "\n\n" + "\\boxed{" + key + "}"

FS = [(q, _build_answer(r, k)) for q, r, k in FS_RAW]

# ---------------------------------------------------------------------------
# Garbage detection patterns
# The 0.6B base model produces garbage after the useful content.
# ---------------------------------------------------------------------------
GARBAGE_MARKERS = [
    r'\n\s*\*\*+',              # Markdown bold start
    r'\n\s*Welcome to',         # Website welcome
    r'\n\s*Website:',           # Website label
    r'\n\s*<strong>',           # HTML tags
    r'\n\s*</?div',             # HTML div
    r'\n\s*<p>',                # HTML paragraph
    r'\n\s*<context>',          # XML-like tags
    r'\n\s*<classify',          # Classification tags
    r'\n\s*<System>',           # System tags
    r'\n\s*\|stop_of_session\|>',
    r'\n\s*\|start_of_session\|>',
    r'\n\s*\|\s*Showing real',
    r'\n\s*Assistant:',         # Chat continuation
    r'\n\s*Human:',             # Chat continuation
    r'\n\s*User:',              # Chat continuation
    r'\n\s*Instructions\s*-',
    r'\n\s*SOLUTION:',
    r'\n\s*SOLUTION ',
    r'\n\s*\*\*Explanation:',
    r'\n\s*Step \d+:',
    r'\n\s*Please feel free',
    r'\n\s*I am an AI',
    r'\n\s*I can help you',
    r'\n\s*Note:',
    r'\n\s*NOTE:',
    r'\n\s*Summary:',
    r'\n\s*SUMMARY:',
    r'\n\s*Answer:',
    r'\n\s*ANSWER:',
]
GARBAGE_RE = re.compile('|'.join(GARBAGE_MARKERS), re.IGNORECASE)

# ---------------------------------------------------------------------------
# Quality filter patterns
# ---------------------------------------------------------------------------
BAD_PATTERNS = [
    "as an ai",
    "as a language model",
    "i cannot",
    "i'm sorry",
    "i apologize",
    "i can't",
    "i cannot provide",
    "i don't have",
    "i do not have",
    "please note",
    "it's important to note",
    "it is important",
    "welcome to my website",
    "feel free to ask",
    "i am an ai",
    "i can help you with",
    "if you have any other questions",
    "don't hesitate to ask",
    "let me know",
    "as an assistant",
    "as your ai",
]

def clean_answer(raw: str) -> str:
    """Remove garbage text after the useful answer."""
    m = GARBAGE_RE.search(raw)
    if m:
        raw = raw[:m.start()].strip()
    return raw.strip()

def is_math_question(text: str) -> bool:
    """Check if a question is a math problem (should be rejected)."""
    t = text.lower()
    # Pure arithmetic expressions
    if re.match(r'^[\d\s\+\-\*\/÷=.]+$', t.strip()):
        return True
    # Command + arithmetic
    if re.match(r'^(compute|calculate|find the result)\s+\d+\s*[\*x÷/\-+]\s*\d+', t):
        return True
    # Standalone arithmetic like "86 ÷ 86 = ?"
    if re.match(r'^\d+\s+[÷*/x+\-]+\s+\d+\s*=?\s*\?$', t.strip()):
        return True
    # Math keywords
    math_keywords = [
        'discount', 'sale price', 'how much do you save',
        'what is the final price', 'angle between', 'square root of',
    ]
    for kw in math_keywords:
        if kw in t:
            return True
    # Price calculations with off
    if re.search(r'(\d+|a)\s+%?\s*off', t):
        return True
    # Distance/speed problems
    if 'going' in t and 'leaves' in t:
        return True
    return False

def is_low_quality(text: str) -> bool:
    """Check if text contains low-quality patterns."""
    t = text.lower()
    if any(p in t for p in BAD_PATTERNS):
        return True
    if "..." in text and len(text) > 100:
        return True
    words = text.split()
    if len(words) < 5:
        return True
    # Check for excessive repetition
    word_counts = Counter(w.lower().rstrip(".,!?;:") for w in words)
    total = len(words)
    for w, c in word_counts.items():
        if len(w) > 3 and c / total >= 0.35:
            return True
    return False

def has_non_latin_heavy(text: str) -> bool:
    """Check if text has too much non-ASCII content."""
    non_ascii = sum(1 for c in text if ord(c) > 127 and c not in '.,!?;:()[]{}\'\""@#$%&*+-/=\\')
    total = len(text)
    if total == 0:
        return False
    return non_ascii / total > 0.25

def is_nearly_identical(q1: str, q2: str) -> bool:
    """Check if two questions are nearly identical (for deduplication)."""
    a, b = set(q1.lower().split()), set(q2.lower().split())
    if not a or not b:
        return False
    return len(a & b) / max(len(a), len(b)) >= 0.95

def token_count(text: str) -> int:
    """Count tokens using the Qwen3 tokenizer."""
    return len(tok.encode(text, add_special_tokens=False))

def make_sample(question: str, raw_answer: str) -> dict | None:
    """Parse raw model output into a clean training sample.

    The base model may or may not produce thinking tokens.
    We always wrap the response in the correct format:
      \n<reasoning>\n\n<final answer>
    If the model does produce thinking tokens, we extract them.
    Otherwise, we use the full cleaned answer as the reasoning and
    create a concise final answer from boxed text or first sentences.
    """
    answer = clean_answer(raw_answer)

    # Extract reasoning: between THINK_START and THINK_END (if present)
    think_match = re.search(
        re.escape(THINK_START) + r'(.*?)' + re.escape(THINK_END),
        answer, re.DOTALL
    )

    # Extract the final answer (after the last thinking end marker)
    end_markers = list(re.finditer(re.escape(THINK_END), answer))
    if end_markers:
        raw_final = answer[end_markers[-1].end():].strip()
    elif think_match:
        raw_final = answer[think_match.end():].strip()
    else:
        raw_final = answer.strip()

    # Clean up final answer
    raw_final = raw_final.lstrip('\n').strip()
    raw_final = raw_final.replace(THINK_START, '').replace(THINK_END, '').strip()

    # Remove chat continuation lines
    lines = raw_final.split('\n')
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r'(?i)^(assistant|human|user|instruction|request|thinking|answer)\s*:', stripped):
            break
        clean_lines.append(line)
    raw_final = '\n'.join(clean_lines).strip()

    if len(raw_final) < 15:
        return None

    if think_match:
        # Model DID produce thinking tokens
        reasoning = think_match.group(1).strip()
        assistant_content = "\n" + reasoning + "\n\n" + raw_final
    else:
        # Model did NOT produce thinking tokens.
        # Wrap the entire answer with thinking tokens.
        # Extract boxed answer if present, otherwise use first 1-2 sentences.
        boxed_match = re.search(r'\\boxed\{([^}]+)\}', answer)
        if boxed_match:
            boxed_key = boxed_match.group(1).strip()
            # Remove the boxed part from reasoning (keep the rest as reasoning)
            reasoning_text = re.sub(r'\s*\\boxed\{[^}]+\}\s*$', '', answer).strip()
            if reasoning_text:
                assistant_content = f"\\n{reasoning_text}\n\n\\boxed{{{boxed_key}}}"
            else:
                assistant_content = f"\\n{answer}\n\n\\boxed{{{boxed_key}}}"
        else:
            # No boxed text - use the full answer as reasoning
            # Create a brief final answer from the first sentence
            sentences = re.split(r'[.!?]+', raw_final)
            brief = sentences[0].strip() if sentences else raw_final[:100]
            if len(brief) > 100:
                brief = brief[:97] + "..."
            assistant_content = f"\\n{raw_final}\n\n{brief}"

    return {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_content},
        ]
    }

# ---------------------------------------------------------------------------
# Question pool management
# ---------------------------------------------------------------------------
QUESTION_POOL_FILE = Path(__file__).parent / "question_pool.json"

def load_question_pool() -> list[str]:
    """Load and shuffle questions from pool file."""
    if not QUESTION_POOL_FILE.exists():
        log.warning("Question pool not found at %s", QUESTION_POOL_FILE)
        return [q for q, _ in FS]
    with open(QUESTION_POOL_FILE, "r", encoding="utf-8") as f:
        pool = json.load(f)
    log.info("Loaded %d questions from pool", len(pool))
    rng.shuffle(pool)
    return pool

_question_pool: list[str] = []
_question_idx: int = 0

def get_next_question() -> str:
    """Get next question from the pool, cycling through."""
    global _question_idx
    if not _question_pool:
        return rng.choice([q for q, _ in FS])
    q = _question_pool[_question_idx % len(_question_pool)]
    _question_idx += 1
    return q

# ---------------------------------------------------------------------------
# Generation parameters (tuned for Qwen3-0.6B-Base)
# ---------------------------------------------------------------------------
GEN_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 512,
    "extra_body": {
        "seed": None,  # Set per-request for diversity
        "repetition_penalty": 1.15,
        "stop_token_ids": [EOT_ID],
        "skip_special_tokens": False,
    },
}

# ---------------------------------------------------------------------------
# Async generation
# ---------------------------------------------------------------------------
async def gen_one(semaphore: asyncio.Semaphore) -> tuple[str, str] | None:
    """Generate one sample. Returns (question, raw_answer) or None on error."""
    async with semaphore:
        # Shuffle few-shot examples each time for diversity
        shuffled = list(FS)
        rng.shuffle(shuffled)

        msgs = []
        for q, a in shuffled:
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})

        q_prompt = get_next_question()
        msgs.append({"role": "user", "content": q_prompt})

        try:
            params = dict(GEN_PARAMS)
            params["extra_body"] = dict(GEN_PARAMS["extra_body"])
            params["extra_body"]["seed"] = rng.randint(0, 2**31)

            resp = await client.chat.completions.create(
                model=MODEL_PATH,
                messages=msgs,
                temperature=params["temperature"],
                top_p=params["top_p"],
                max_tokens=params["max_tokens"],
                extra_body=params["extra_body"],
            )
            content = resp.choices[0].message.content or ""
            # Trim at </assistant> if present
            content = content.split("</assistant>")[0].strip()
            return (q_prompt, content)
        except Exception as e:
            err_str = str(e).lower()
            if "rate limit" in err_str or "429" in err_str:
                await asyncio.sleep(5)
            elif "timeout" in err_str:
                await asyncio.sleep(2)
            else:
                log.debug("Generation error: %s", e)
            return None

async def run_batch(semaphore: asyncio.Semaphore) -> list[tuple[str, str]]:
    """Run one batch of concurrent generations."""
    tasks = [gen_one(semaphore) for _ in range(BATCH_SIZE)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    samples = []
    for r in results:
        if isinstance(r, Exception):
            continue
        if r is None:
            continue
        q, a = r
        samples.append((q, a))
    return samples

# ---------------------------------------------------------------------------
# Filter pipeline
# ---------------------------------------------------------------------------
def filter_sample(question: str, answer: str, seen: dict) -> dict | None:
    """Apply all filters and return sample dict or None.

    Deduplication is based on the answer text, not the question,
    so the same question with different answers is accepted.
    """
    q = question.strip()
    a = answer.strip()

    if not q or not a:
        return None

    # Reject math questions
    if is_math_question(q):
        return None

    # Basic length checks
    if len(q) < 8:
        return None

    # Non-Latin check
    if has_non_latin_heavy(a):
        return None

    # Quality check
    if is_low_quality(q + " " + a):
        return None

    # Parse into sample format
    sample = make_sample(q, a)
    if sample is None:
        return None

    final_answer = sample["messages"][2]["content"].strip()
    if len(final_answer) < 15:
        return None

    # Token budget check: question + assistant content < 1024 tokens
    total_tokens = token_count(q) + token_count(final_answer)
    if total_tokens > 1024:
        return None

    # Dedup against seen ANSWER texts (allow same question, different answer)
    # Use a hash of the answer text to detect exact/duplicate answers
    answer_hash = hash(final_answer.lower().strip())
    if answer_hash in seen:
        return None

    return sample

# ---------------------------------------------------------------------------
# Resumable I/O
# ---------------------------------------------------------------------------
def load_existing(path: Path) -> list[dict]:
    """Load already-generated samples (for resuming)."""
    if not path.exists():
        return []
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return samples

def save_samples(samples: list[dict], path: Path):
    """Append samples to JSONL file."""
    with open(path, "a", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------
async def main():
    log.info("=" * 60)
    log.info("Qwen3-0.6B-Base General QA Data Generation")
    log.info("Target: %d | Batch: %d | Max attempts: %d | Concurrency: %d",
             TARGET_SAMPLES, BATCH_SIZE, MAX_TOTAL_ATTEMPTS, MAX_CONCURRENT)
    log.info("Params: temp=%.1f top_p=%.2f rep_pen=%.2f max_tok=%d",
             GEN_PARAMS["temperature"], GEN_PARAMS["top_p"],
             GEN_PARAMS["extra_body"]["repetition_penalty"],
             GEN_PARAMS["max_tokens"])
    log.info("Thinking tokens: START=%r END=%r", THINK_START, THINK_END)
    log.info("Output: %s", OUT_FILE)
    log.info("=" * 60)

    # Load existing (resume support)
    existing = load_existing(OUT_FILE)
    log.info("Loaded %d existing samples from %s", len(existing), OUT_FILE)

    # Load question pool
    global _question_pool, _question_idx
    _question_pool = load_question_pool()
    _question_idx = 0

    # Build seen questions set from existing samples
    seen_answers: set = set()
    for s in existing:
        msgs = s.get("messages", [])
        if len(msgs) >= 3:
            answer_text = msgs[2].get("content", "").strip().lower()
            if answer_text:
                seen_answers.add(hash(answer_text))

    collected = list(existing)
    total_attempted = 0
    total_rejected = 0
    batch_num = 0
    start_time = time.time()

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    log.info("Starting generation loop...")

    while len(collected) < TARGET_SAMPLES and total_attempted < MAX_TOTAL_ATTEMPTS:
        batch_num += 1
        total_attempted += BATCH_SIZE

        raw_samples = await run_batch(semaphore)
        new_valid = []

        for q, a in raw_samples:
            sample = filter_sample(q, a, seen_answers)
            if sample is not None:
                answer_text = sample["messages"][2]["content"].strip().lower()
                seen_answers.add(hash(answer_text))
                new_valid.append(sample)
            else:
                total_rejected += 1

        if new_valid:
            collected.extend(new_valid)
            save_samples(new_valid, OUT_FILE)

        # Progress report
        elapsed = time.time() - start_time
        rate = len(collected) / max(elapsed, 1) * 60
        quality = len(new_valid) / max(len(raw_samples), 1) * 100
        pct = len(collected) / TARGET_SAMPLES * 100

        log.info(
            "batch=%04d | gen=%d valid=%d | "
            "total=%d/%d (%.1f%%) | quality=%.1f%% | rate=%.0f/min | elapsed=%.0fm",
            batch_num, len(raw_samples), len(new_valid),
            len(collected), TARGET_SAMPLES, pct,
            quality, rate, elapsed / 60,
        )

        await asyncio.sleep(0.2)

    # Final report
    elapsed = time.time() - start_time
    log.info("=" * 60)
    log.info("Generation complete!")
    log.info("Total valid:     %d / %d (%.1f%%)", len(collected), TARGET_SAMPLES,
             len(collected) / TARGET_SAMPLES * 100)
    log.info("Total rejected:  %d", total_rejected)
    log.info("Time:            %.1f minutes", elapsed / 60)
    log.info("Output file:     %s", OUT_FILE)
    log.info("Output size:     %.1f MB", OUT_FILE.stat().st_size / 1e6)

    # Save stats
    stats = {
        "target": TARGET_SAMPLES,
        "collected": len(collected),
        "rejected": total_rejected,
        "elapsed_seconds": round(elapsed, 1),
        "batches": batch_num,
        "timestamp": datetime.now().isoformat(),
    }
    stats_path = OUT / "generation_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Stats saved to: %s", stats_path)

if __name__ == "__main__":
    asyncio.run(main())
