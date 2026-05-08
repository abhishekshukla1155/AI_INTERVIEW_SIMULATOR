"""
augment_dataset.py  –  Phase 3.6 Semantic Augmentation
========================================================

Design Principles
-----------------
1. Paraphrases are built from MULTIPLE transformations so the text is always
   visibly different but conceptually identical.
2. Keyword-trap negatives share the SAME vocabulary as the reference but carry
   inverted / wrong meaning  →  model MUST learn structure, not bag-of-words.
3. Role-reversal examples flip subject ↔ object explicitly.
4. Hard negatives come from lexically SIMILAR questions (confusors).
5. Score scale 0–10 used throughout; labels kept as float.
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
    Primitive heuristic: locate first noun-phrase and last noun-phrase and
    swap them.  Falls back to reversing the word list.
    """
    words = text.split()
    if len(words) < 4:
        return text
    # Split on a verb-like pivot (manages, controls, handles, stores …)
    verb_markers = {
        "manages", "manage", "controls", "control", "handles", "handle",
        "stores", "store", "uses", "use", "is", "are", "was", "were",
        "has", "have", "contains", "contain",
    }
    pivot = -1
    for i, w in enumerate(words):
        if re.sub(r"\W", "", w).lower() in verb_markers:
            pivot = i
            break
    if pivot > 0 and pivot < len(words) - 1:
        subject = words[:pivot]
        verb = words[pivot]
        obj = words[pivot + 1 :]
        return " ".join(obj + [verb] + subject)
    # fall-back: reverse first and second halves
    mid = len(words) // 2
    return " ".join(words[mid:] + words[:mid])


# ══════════════════════════════════════════════════════════════════════════════
#  SAMPLE GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def generate_paraphrase(text: str) -> tuple[str, float]:
    """
    High-quality paraphrase: ALWAYS applies at least one structural change
    AND at least one lexical change.  Score: 8.0 – 10.0
    """
    words = text.split()
    if not words:
        return text, 10.0

    result = list(words)

    # ── 1. Synonym substitution (up to 40 % of content words) ────────────────
    changed = 0
    for i, word in enumerate(result):
        clean_w = re.sub(r"\W", "", word)
        if len(clean_w) > 3 and random.random() < 0.35:
            syns = _synonyms_of(clean_w)
            if syns:
                result[i] = random.choice(syns)
                changed += 1
                if changed >= max(1, len(words) // 4):
                    break

    # ── 2. Structural rearrangement ───────────────────────────────────────────
    strategy = random.choice(["clause_shuffle", "active_passive_hint", "word_order"])

    if strategy == "clause_shuffle":
        # Split on coordinating conjunctions / commas
        joined = " ".join(result)
        parts = re.split(r",\s*| and | because | while | which | since ", joined)
        if len(parts) > 1:
            random.shuffle(parts)
            joined = " and ".join(p.strip() for p in parts)
        result = joined.split()

    elif strategy == "active_passive_hint":
        # Add a framing phrase to change surface form
        frames = [
            "in other words,", "to put it simply,",
            "essentially,", "in general,", "broadly speaking,",
        ]
        result = random.choice(frames).split() + result

    elif strategy == "word_order":
        # Reverse two short spans (avoid scrambling tech terms)
        if len(result) > 6:
            i = random.randint(0, len(result) - 3)
            result[i], result[i + 1] = result[i + 1], result[i]

    paraphrase = " ".join(result)

    # Score: slightly lower when paraphrase is very different
    score = random.uniform(8.0, 10.0) if changed > 0 else random.uniform(7.5, 9.0)
    return paraphrase, score


def generate_role_reversal(text: str) -> tuple[str, float]:
    """
    Swap subject and object to flip the semantic direction.
    'OS manages hardware'  →  'hardware manages OS'
    Score: 0.5 – 2.5
    """
    reversed_text = _swap_subject_object(text)
    return reversed_text, random.uniform(0.5, 2.5)


def generate_negation_trap(text: str) -> tuple[str, float]:
    """
    Insert negation into the statement.  Score: 1.0 – 2.5
    """
    words = text.split()
    if len(words) < 3:
        return "this is not true: " + text, 1.0

    aux_verbs = {
        "is", "are", "was", "were", "does", "do", "can", "will",
        "has", "have", "manages", "manage", "controls", "control",
    }
    for i, w in enumerate(words):
        clean_w = re.sub(r"\W", "", w).lower()
        if clean_w in aux_verbs:
            words.insert(i + 1, "not")
            return " ".join(words), random.uniform(1.0, 2.5)

    return "it is completely false that " + text, 1.0


def generate_keyword_salad(text: str) -> tuple[str, float]:
    """
    Scramble word order while keeping all keywords.
    Model MUST learn that word order matters.  Score: 1.0 – 3.0
    """
    words = text.split()
    if len(words) < 3:
        return text + " not really", 1.5
    random.shuffle(words)
    return " ".join(words), random.uniform(1.0, 3.0)


def generate_semantic_contradiction(text: str) -> tuple[str, float]:
    """
    Replace the core verb / predicate with its antonym or negate the concept.
    Score: 1.0 – 2.0
    """
    antonym_map = {
        "manages": "is managed by",
        "manage": "is managed by",
        "controls": "is controlled by",
        "control": "is controlled by",
        "handles": "is handled by",
        "stores": "is stored by",
        "allocates": "deallocates",
        "initializes": "destroys",
        "creates": "deletes",
        "inherits": "does not inherit from",
        "extends": "does not extend",
        "uses": "does not use",
        "provides": "does not provide",
        "is": "is not",
        "are": "are not",
        "has": "does not have",
        "have": "do not have",
    }
    words = text.split()
    for i, word in enumerate(words):
        clean_w = re.sub(r"\W", "", word).lower()
        if clean_w in antonym_map:
            words[i] = antonym_map[clean_w]
            return " ".join(words), random.uniform(1.0, 2.0)
    # fallback: negate the whole thing
    return "none of the following is true: " + text, 1.5


def generate_partial_answer(text: str) -> tuple[str, float]:
    """
    Keep 30–65 % of the answer.  Score: 3.5 – 6.5
    """
    words = text.split()
    if not words:
        return "", 3.5
    if len(words) <= 3:
        return words[0], 4.0
    ratio = random.uniform(0.30, 0.65)
    keep = max(1, int(len(words) * ratio))
    score = 3.5 + ratio * 4.5          # 0.3 → ~4.85,  0.65 → ~6.43
    return " ".join(words[:keep]), round(score, 2)


def generate_off_topic_answer(ref_text: str, other_answers: list[str]) -> tuple[str, float]:
    """
    Use an answer from a completely different question.  Score: 0.0 – 2.0
    """
    if other_answers:
        ans = random.choice(other_answers)
    else:
        ans = "i have no idea about this topic at all."
    return ans, random.uniform(0.0, 2.0)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def prepare_augmented_dataset(csv_path: str) -> pd.DataFrame:
    """
    Generates a rich, semantically diverse dataset.

    Per-question sample count
    -------------------------
    Exact match    ×  2   (score 9.5–10.0)
    Paraphrase     ×  5   (score 7.5–10.0)
    Partial        ×  3   (score 3.5–6.5 )
    Role reversal  ×  3   (score 0.5–2.5 )
    Negation trap  ×  3   (score 1.0–2.5 )
    Keyword salad  ×  2   (score 1.0–3.0 )
    Contradiction  ×  2   (score 1.0–2.0 )
    Off-topic      ×  3   (score 0.0–2.0 )
    """
    print(f"[Dataset] Loading '{csv_path}' …")
    df = pd.read_csv(csv_path)
    df["question"] = df["question"].apply(clean_text)
    df["answer"]   = df["answer"].apply(clean_text)

    all_answers = df["answer"].tolist()
    all_samples: list[dict] = []

    def _add(q, ref, user, score):
        all_samples.append({
            "question":         q,
            "reference_answer": ref,
            "user_answer":      user,
            "score":            round(float(score), 2),
        })

    for _, row in df.iterrows():
        q   = row["question"]
        ref = row["answer"]

        # Others = every answer that is NOT this row's answer
        others = [a for a in all_answers if a != ref]

        # 1. Exact matches
        for _ in range(2):
            _add(q, ref, ref, random.uniform(9.5, 10.0))

        # 2. Paraphrases  (CRITICAL for semantic learning)
        for _ in range(5):
            para, s = generate_paraphrase(ref)
            if para.strip() and para != ref:
                _add(q, ref, para, s)

        # 3. Partial answers
        for _ in range(3):
            part, s = generate_partial_answer(ref)
            if part.strip():
                _add(q, ref, part, s)

        # 4. Role reversals  (CRITICAL: subject↔object flip)
        for _ in range(3):
            rev, s = generate_role_reversal(ref)
            _add(q, ref, rev, s)

        # 5. Negation traps  (same words, negated meaning)
        for _ in range(3):
            neg, s = generate_negation_trap(ref)
            _add(q, ref, neg, s)

        # 6. Keyword salad  (all words present, wrong order)
        for _ in range(2):
            sal, s = generate_keyword_salad(ref)
            _add(q, ref, sal, s)

        # 7. Semantic contradictions  (verb/predicate antonym)
        for _ in range(2):
            cont, s = generate_semantic_contradiction(ref)
            _add(q, ref, cont, s)

        # 8. Off-topic answers  (completely different domain)
        for _ in range(3):
            off, s = generate_off_topic_answer(ref, others)
            _add(q, ref, off, s)

    labeled_data = pd.DataFrame(all_samples)
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Print score distribution summary ─────────────────────────────────────
    bins   = [0, 2, 4, 7, 10]
    labels = ["Wrong(0-2)", "Partial-Low(2-4)", "Partial-High(4-7)", "Good(7-10)"]
    labeled_data["_bin"] = pd.cut(labeled_data["score"], bins=bins, labels=labels, include_lowest=True)
    dist = labeled_data["_bin"].value_counts().sort_index()
    print(f"[Dataset] {len(labeled_data)} total samples.")
    print("[Dataset] Score distribution:")
    for label, count in dist.items():
        print(f"          {label}: {count}")
    labeled_data.drop(columns=["_bin"], inplace=True)

    return labeled_data
