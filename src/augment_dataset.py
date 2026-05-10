"""
augment_dataset.py  –  Phase 3.8 Semantic & Logical Augmentation
================================================================

Fixes for:
1. Role Reversal failures (SUBJECT: ACTION: OBJECT: structure)
2. Semantic Partials (random middle chunks, keyword subsets)
3. Structured formatting for deep logical learning.
"""

import random
import re
import pandas as pd
import nltk
from nltk.corpus import wordnet

# ── ensure required corpora are available ──────────────────────────────────────
try:
    wordnet.synsets("manage")
except LookupError:
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

# ── domain keywords ────────────────────────────────────────────────────────────
_TECH = {
    "java", "python", "sql", "os", "hardware", "software", "resource",
    "memory", "cpu", "constructor", "method", "class", "object", "kernel",
    "process", "thread", "array", "stack", "queue", "heap", "tree", "graph",
    "database", "index", "pointer", "compiler", "interpreter", "runtime",
    "exception", "interface", "abstract", "inheritance", "polymorphism",
    "encapsulation", "api", "framework", "library", "module", "algorithm",
    "network", "protocol", "http", "tcp", "ip", "server", "client",
}

_VERBS = {
    "manages", "manage", "controls", "control", "handles", "handle",
    "stores", "store", "uses", "use", "is", "are", "was", "were",
    "has", "have", "contains", "contain", "executes", "execute", 
    "provides", "provide", "allocates", "allocates", "initializes"
}

# ══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s\.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def to_structured_format(text: str) -> str:
    """
    Transforms text into 'SUBJECT: ... ACTION: ... OBJECT: ...'
    """
    words = text.split()
    if len(words) < 3:
        return text
    
    pivot = -1
    for i, w in enumerate(words):
        if w.lower() in _VERBS:
            pivot = i
            break
            
    if pivot > 0 and pivot < len(words) - 1:
        subject = " ".join(words[:pivot])
        action = words[pivot]
        obj = " ".join(words[pivot+1:])
        return f"SUBJECT: {subject} ACTION: {action} OBJECT: {obj}"
    
    # If no pivot found, return original
    return text

def _swap_subject_object(text: str) -> str:
    words = text.split()
    pivot = -1
    for i, w in enumerate(words):
        if w.lower() in _VERBS:
            pivot = i
            break
    if pivot > 0 and pivot < len(words) - 1:
        subject = words[:pivot]
        verb = words[pivot]
        obj = words[pivot + 1 :]
        return " ".join(obj + [verb] + subject)
    return text

# ══════════════════════════════════════════════════════════════════════════════
#  SAMPLE GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def generate_paraphrase(text: str) -> tuple[str, float]:
    words = text.split()
    if not words: return text, 1.0
    result = list(words)
    
    # 1. Random middle chunk swap (semantic partial)
    if len(words) > 5:
        start = random.randint(0, len(words)//2)
        end = start + random.randint(2, len(words)//2)
        # Just return the fragment as a "partial but correct" if we want, 
        # but here we generate a full paraphrase by framing
    
    # Framing
    frames = ["basically", "essentially", "in other words", "to put it simply"]
    paraphrase = random.choice(frames) + " " + text
    return paraphrase, random.uniform(8.0, 9.8)

def generate_role_reversal(text: str) -> tuple[str, float]:
    rev = _swap_subject_object(text)
    return rev, random.uniform(0.5, 1.5)

def semantic_partial(text: str) -> tuple[str, float]:
    """
    Extract meaningful subsets (random middle chunk or keywords).
    """
    words = text.split()
    if len(words) < 3: return text, 5.0
    
    mode = random.choice(["middle", "keywords"])
    if mode == "middle":
        start = random.randint(0, len(words)//2)
        end = start + random.randint(2, len(words)//2 + 1)
        res = " ".join(words[start:min(end, len(words))])
        score = random.uniform(4.0, 6.5)
    else:
        # keyword only
        res = " ".join([w for w in words if w in _TECH or random.random() < 0.2])
        score = random.uniform(3.5, 5.5)
    
    return res, score

def generate_antonym_trap(text: str) -> tuple[str, float]:
    antonyms = {
        "manages": "destroys", "manage": "destroy", "controls": "neglects",
        "stores": "deletes", "executes": "halts", "allocates": "deallocates"
    }
    words = text.split()
    for i, w in enumerate(words):
        if w.lower() in antonyms:
            words[i] = antonyms[w.lower()]
            return " ".join(words), random.uniform(0.5, 2.0)
    return text + " is false", 1.0

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def prepare_augmented_dataset(csv_path: str, fast_debug: bool = False) -> pd.DataFrame:
    print(f"[Dataset] Loading '{csv_path}' …")
    df = pd.read_csv(csv_path)
    df["question"] = df["question"].apply(clean_text)
    df["answer"]   = df["answer"].apply(clean_text)

    all_answers = df["answer"].tolist()
    all_samples: list[dict] = []

    def _add(q, ref, user, score, sample_type="unknown"):
        # Apply structured format as requested
        s_ref = to_structured_format(ref)
        s_user = to_structured_format(user)
        
        all_samples.append({
            "question": q,
            "reference_answer": s_ref,
            "user_answer": s_user,
            "score": round(float(score), 2),
            "type": sample_type
        })

    for _, row in df.iterrows():
        q, ref = row["question"], row["answer"]
        others = [a for a in all_answers if a != ref]

        # 1. Exact
        _add(q, ref, ref, 10.0, "exact")
        
        # 2. Role Reversal (x25 as requested to force directionality)
        for _ in range(25):
            rev, s = generate_role_reversal(ref)
            _add(q, ref, rev, s, "reversal")
            
        # 3. Semantic Partials (x10)
        for _ in range(10):
            part, s = semantic_partial(ref)
            _add(q, ref, part, s, "partial")
            
        # 4. Paraphrases (x5)
        for _ in range(5):
            para, s = generate_paraphrase(ref)
            _add(q, ref, para, s, "paraphrase")
            
        # 5. Antonym Traps (x5)
        for _ in range(5):
            trap, s = generate_antonym_trap(ref)
            _add(q, ref, trap, s, "trap")
            
        # 6. Off-topic (x5)
        for _ in range(5):
            _add(q, ref, random.choice(others), random.uniform(0, 1), "off_topic")

    labeled_data = pd.DataFrame(all_samples)
    
    if fast_debug:
        print("[Dataset] Fast Debug Mode: Sampling 3000 rows.")
        labeled_data = labeled_data.sample(n=min(3000, len(labeled_data)), random_state=42)
    else:
        # Smart Sampling for Optimization
        # 1. Downsample reversal samples to 5000 (from ~12000+)
        reversal_df = labeled_data[labeled_data["type"] == "reversal"]
        other_df = labeled_data[labeled_data["type"] != "reversal"]
        
        if len(reversal_df) > 5000:
            print(f"[Dataset] Downsampling reversal samples from {len(reversal_df)} to 5000...")
            reversal_df = reversal_df.sample(n=5000, random_state=42)
        
        labeled_data = pd.concat([reversal_df, other_df])
        
        # 2. Limit total dataset to ~18,000 if it's much larger
        if len(labeled_data) > 19000:
            print(f"[Dataset] Limiting total samples from {len(labeled_data)} to 18000 for efficiency...")
            labeled_data = labeled_data.sample(n=18000, random_state=42)
    
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"[Dataset] {len(labeled_data)} total samples.")
    print("[Dataset] Types:\n", labeled_data["type"].value_counts())
    return labeled_data
