"""
augment_dataset.py  –  Phase 3.7 Semantic & Logical Augmentation
================================================================

Fixes for:
1. Role Reversal failures (subject-object inversion)
2. Partial answer over-scoring (incompleteness) - Semantic Subsets
3. Keyword traps (antonyms)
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

# ── domain keywords we must NOT replace with synonyms ─────────────────────────
_TECH = {
    "java", "python", "sql", "os", "hardware", "software", "resource",
    "memory", "cpu", "constructor", "method", "class", "object", "kernel",
    "process", "thread", "array", "stack", "queue", "heap", "tree", "graph",
    "database", "index", "pointer", "compiler", "interpreter", "runtime",
    "exception", "interface", "abstract", "inheritance", "polymorphism",
    "encapsulation", "api", "framework", "library", "module", "algorithm",
    "network", "protocol", "http", "tcp", "ip", "server", "client",
}


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Lowercase, keep only word-chars, spaces and periods."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s\.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _synonyms_of(word: str) -> list[str]:
    """Return single-token synonyms from WordNet, skipping tech keywords."""
    if word.lower() in _TECH:
        return []
    syns = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if name.lower() != word.lower() and " " not in name:
                syns.add(name.lower())
    return list(syns)


def _swap_subject_object(text: str) -> str:
    """
    Improved heuristic: locate common verbs and swap text around them.
    """
    words = text.split()
    if len(words) < 3:
        return text
        
    verb_markers = {
        "manages", "manage", "controls", "control", "handles", "handle",
        "stores", "store", "uses", "use", "is", "are", "was", "were",
        "has", "have", "contains", "contain", "executes", "execute", "provides", "provide"
    }
    
    pivot = -1
    for i, w in enumerate(words):
        clean_w = re.sub(r"\W", "", w).lower()
        if clean_w in verb_markers:
            pivot = i
            break
            
    if pivot > 0 and pivot < len(words) - 1:
        subject = words[:pivot]
        verb = words[pivot]
        obj = words[pivot + 1 :]
        # hardware and software resources manage the os
        return " ".join(obj + [verb] + subject)
    
    # Fallback: reverse segments
    mid = len(words) // 2
    return " ".join(words[mid:] + words[:mid])


# ══════════════════════════════════════════════════════════════════════════════
#  SAMPLE GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def generate_paraphrase(text: str) -> tuple[str, float]:
    """
    Score: 8.0 – 10.0
    """
    words = text.split()
    if not words:
        return text, 10.0

    result = list(words)
    changed = 0
    for i, word in enumerate(result):
        clean_w = re.sub(r"\W", "", word)
        if len(clean_w) > 3 and random.random() < 0.35:
            syns = _synonyms_of(clean_w)
            if syns:
                result[i] = random.choice(syns)
                changed += 1
                if changed >= max(1, len(words) // 3):
                    break

    strategy = random.choice(["clause_shuffle", "active_passive_hint", "word_order"])
    if strategy == "clause_shuffle":
        joined = " ".join(result)
        parts = re.split(r",\s*| and | because | while | which | since ", joined)
        if len(parts) > 1:
            random.shuffle(parts)
            joined = " and ".join(p.strip() for p in parts)
        result = joined.split()
    elif strategy == "active_passive_hint":
        frames = ["basically", "essentially", "broadly", "in short"]
        result = [random.choice(frames)] + result
    elif strategy == "word_order":
        if len(result) > 5:
            i = random.randint(0, len(result) - 2)
            result[i], result[i+1] = result[i+1], result[i]

    paraphrase = " ".join(result)
    return paraphrase, random.uniform(8.0, 9.8)


def generate_role_reversal(text: str) -> tuple[str, float]:
    """
    Logical failure: direction of meaning flipped.
    Score: 0.5 – 1.5
    """
    reversed_text = _swap_subject_object(text)
    return reversed_text, random.uniform(0.5, 1.5)


def generate_negation_trap(text: str) -> tuple[str, float]:
    """Score: 0.5 – 1.5"""
    words = text.split()
    if len(words) < 3:
        return "not " + text, 1.0

    aux_verbs = {"is", "are", "was", "were", "does", "do", "can", "will", "has", "have"}
    for i, w in enumerate(words):
        if re.sub(r"\W", "", w).lower() in aux_verbs:
            words.insert(i + 1, "not")
            return " ".join(words), random.uniform(0.5, 1.5)
    return "it is wrong that " + text, 1.0


def semantic_partial(words):
    """
    Extract a meaningful subset of concepts (random start/end) 
    instead of just prefix truncation.
    """
    if len(words) <= 2:
        return " ".join(words)
    
    start = random.randint(0, len(words) // 2)
    end = start + random.randint(2, len(words) // 2 + 1)
    end = min(end, len(words))
    
    return " ".join(words[start:end])


def generate_graded_partial(text: str) -> list[tuple[str, float]]:
    """
    Generate multiple levels of incompleteness using semantic fragments.
    """
    words = text.split()
    if len(words) < 4:
        return [(words[0], 3.0)] if words else []
        
    samples = []
    # 1. Very brief (random fragment) -> Score 3-5
    samples.append((semantic_partial(words), random.uniform(3.0, 5.0)))
    
    # 2. Medium partial (another fragment) -> Score 5-7
    samples.append((semantic_partial(words), random.uniform(5.0, 7.0)))
    
    return samples


def generate_antonym_trap(text: str) -> tuple[str, float]:
    """
    Keyword trap: Same structure, opposite core meaning.
    Score: 0.5 – 2.0
    """
    antonyms = {
        "manages": "destroys",
        "manage": "destroy",
        "controls": "neglects",
        "control": "neglect",
        "stores": "deletes",
        "store": "delete",
        "executes": "halts",
        "execute": "halt",
        "provides": "removes",
        "provide": "remove",
        "allocates": "deallocates",
        "initializes": "terminates"
    }
    words = text.split()
    for i, w in enumerate(words):
        clean_w = re.sub(r"\W", "", w).lower()
        if clean_w in antonyms:
            words[i] = antonyms[clean_w]
            return " ".join(words), random.uniform(0.5, 2.0)
    return text + " is not the case", 1.0


def generate_off_topic(other_answers: list[str]) -> tuple[str, float]:
    return random.choice(other_answers), random.uniform(0.0, 1.5)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def prepare_augmented_dataset(csv_path: str) -> pd.DataFrame:
    print(f"[Dataset] Loading '{csv_path}' …")
    df = pd.read_csv(csv_path)
    df["question"] = df["question"].apply(clean_text)
    df["answer"]   = df["answer"].apply(clean_text)

    all_answers = df["answer"].tolist()
    all_samples: list[dict] = []

    def _add(q, ref, user, score, sample_type="unknown"):
        all_samples.append({
            "question": q,
            "reference_answer": ref,
            "user_answer": user,
            "score": round(float(score), 2),
            "type": sample_type
        })

    for _, row in df.iterrows():
        q, ref = row["question"], row["answer"]
        others = [a for a in all_answers if a != ref]

        # 1. Exact (x3) - Increase representation
        for _ in range(3):
            _add(q, ref, ref, 10.0, "exact")
        
        # 2. Paraphrases (x8) - Increase representation
        for _ in range(8):
            p, s = generate_paraphrase(ref)
            _add(q, ref, p, s, "paraphrase")
            
        # 3. Semantic Partials (x6) - More variations
        for _ in range(3):
            partials = generate_graded_partial(ref)
            for p, s in partials:
                _add(q, ref, p, s, "partial")
                
        # 4. Role Reversals (x10) - High volume to force logic (As requested)
        for _ in range(10):
            rev, s = generate_role_reversal(ref)
            _add(q, ref, rev, s, "reversal")
            
        # 5. Antonym Traps (x6)
        for _ in range(6):
            trap, s = generate_antonym_trap(ref)
            _add(q, ref, trap, s, "trap")
            
        # 6. Negation Traps (x4)
        for _ in range(4):
            neg, s = generate_negation_trap(ref)
            _add(q, ref, neg, s, "negation")
            
        # 7. Off-topic (x4)
        for _ in range(4):
            off, s = generate_off_topic(others)
            _add(q, ref, off, s, "off_topic")

    labeled_data = pd.DataFrame(all_samples)
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"[Dataset] {len(labeled_data)} total samples.")
    print("[Dataset] Sample Types Distribution:")
    print(labeled_data["type"].value_counts())

    return labeled_data
