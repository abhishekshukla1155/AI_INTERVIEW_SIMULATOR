"""
augment_dataset.py — Phase 3.6 Semantic Augmentation Engine

Strategy:
  - Template-based paraphrasing using domain-specific CS synonym maps
    (random-word replacement fails because WordNet synonyms are out-of-domain)
  - Explicit structural traps: negation, role-reversal, subject-object swap
  - Hard negatives: lexical distractors from the same topic cluster
  - Semantic contrast pairs: subtle single-word differences that flip meaning
  - Score labels are tightly controlled to create clear gradient signal
"""

import re
import random
import pandas as pd

# ---------------------------------------------------------------------------
# Domain-specific semantic synonym map for CS interview answers
# These are semantically equivalent rewrites the model MUST learn to score high
# ---------------------------------------------------------------------------
SEMANTIC_MAP = {
    'manages':      ['controls', 'handles', 'oversees', 'administers', 'coordinates'],
    'controls':     ['manages', 'handles', 'governs', 'regulates'],
    'handles':      ['manages', 'processes', 'deals with', 'takes care of'],
    'stores':       ['saves', 'holds', 'retains', 'maintains', 'keeps'],
    'creates':      ['instantiates', 'generates', 'produces', 'builds', 'constructs'],
    'uses':         ['utilizes', 'employs', 'leverages', 'applies'],
    'allows':       ['enables', 'permits', 'facilitates'],
    'provides':     ['offers', 'supplies', 'gives', 'delivers'],
    'contains':     ['holds', 'includes', 'has', 'encompasses'],
    'executes':     ['runs', 'performs', 'carries out', 'processes'],
    'runs':         ['executes', 'operates', 'processes'],
    'represents':   ['denotes', 'stands for', 'symbolizes', 'indicates'],
    'implements':   ['realizes', 'carries out', 'applies'],
    'ensures':      ['guarantees', 'assures', 'makes certain'],
    'defines':      ['specifies', 'declares', 'describes', 'establishes'],
    'extends':      ['inherits from', 'builds upon', 'derives from'],
    'overrides':    ['replaces', 'redefines', 'overwrites'],
    'allocates':    ['assigns', 'reserves', 'sets aside'],
    'returns':      ['gives back', 'outputs', 'yields', 'provides'],
    'accesses':     ['reads', 'retrieves', 'fetches', 'gets'],
    'modifies':     ['changes', 'updates', 'alters', 'edits'],
    'calls':        ['invokes', 'triggers', 'executes'],
    'refers':       ['points', 'indicates', 'denotes'],
    'loads':        ['reads', 'imports', 'fetches'],
    'terminates':   ['ends', 'stops', 'finishes', 'kills'],
    'initializes':  ['sets up', 'configures', 'prepares', 'bootstraps'],
    'inherits':     ['derives from', 'extends', 'gets from parent'],
    'abstract':     ['general', 'non-concrete', 'base'],
    'high-level':   ['abstracted', 'platform-independent', 'human-readable'],
    'low-level':    ['machine-level', 'hardware-close', 'platform-specific'],
    'efficient':    ['fast', 'optimized', 'performant'],
    'dynamic':      ['runtime', 'flexible', 'adaptive'],
    'static':       ['compile-time', 'fixed', 'immutable'],
    'unique':       ['distinct', 'singular', 'exclusive'],
    'multiple':     ['several', 'many', 'various'],
    'single':       ['one', 'individual', 'sole'],
    'specific':     ['particular', 'designated', 'defined'],
    'general':      ['broad', 'generic', 'universal'],
}

# Words that MUST NOT be replaced (technical nouns that define the topic)
PROTECTED_WORDS = {
    'java', 'python', 'c', 'sql', 'html', 'css', 'api', 'os', 'cpu', 'ram',
    'hardware', 'software', 'database', 'network', 'server', 'client', 'memory',
    'constructor', 'destructor', 'method', 'function', 'class', 'object', 'interface',
    'array', 'list', 'stack', 'queue', 'tree', 'graph', 'hash', 'pointer', 'reference',
    'heap', 'thread', 'process', 'kernel', 'compiler', 'interpreter', 'runtime',
    'variable', 'constant', 'type', 'exception', 'error', 'loop', 'recursion',
    'algorithm', 'data', 'structure', 'file', 'stream', 'socket', 'port', 'protocol',
    'http', 'tcp', 'ip', 'dns', 'ssl', 'rest', 'json', 'xml'
}

# ---------------------------------------------------------------------------
# Text Utilities
# ---------------------------------------------------------------------------

def clean_text(text):
    """Minimal cleaning: lowercase, remove special chars, keep periods."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s\.]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _apply_semantic_substitution(text, substitution_rate=0.35):
    """
    Replace verbs/adjectives using domain SEMANTIC_MAP.
    Only replaces known CS verbs — avoids corrupting meaning via out-of-domain WordNet.
    """
    words = text.split()
    result = []
    changed = False
    for word in words:
        clean_w = re.sub(r'\W', '', word.lower())
        if clean_w in SEMANTIC_MAP and clean_w not in PROTECTED_WORDS and random.random() < substitution_rate:
            replacement = random.choice(SEMANTIC_MAP[clean_w])
            # Preserve leading/trailing punctuation
            result.append(word.replace(clean_w, replacement))
            changed = True
        else:
            result.append(word)
    return ' '.join(result), changed


def _find_and_swap_subject_object(text):
    """
    Detect patterns like 'A manages B' and return swapped 'B manages A'.
    Uses regex for simple SVO (Subject-Verb-Object) patterns.
    Returns (swapped_text, success_bool)
    """
    # Match: <noun phrase> <verb> <noun phrase>
    # Simplified: first word cluster VERB second word cluster
    svo_pattern = re.compile(
        r'^((?:the |an |a |an operating system|[\w\-]+\s?){1,3})'   # subject
        r'(manages|controls|handles|uses|calls|contains|extends|'
        r'overrides|stores|creates|runs|executes|provides|defines)'  # verb
        r'(\s+.+)$',                                                 # object
        re.IGNORECASE
    )
    m = svo_pattern.match(text.strip())
    if m:
        subj = m.group(1).strip()
        verb = m.group(2).strip()
        obj  = m.group(3).strip()
        return f"{obj} {verb} {subj}", True
    return text, False


# ---------------------------------------------------------------------------
# (A) Paraphrase Generator — same meaning, different wording
# Score: 8.0 – 10.0
# ---------------------------------------------------------------------------

def generate_paraphrase(text):
    """
    Generates a semantically equivalent paraphrase.
    Strategy: semantic substitution using domain SEMANTIC_MAP + optional clause reorder.
    """
    result, changed = _apply_semantic_substitution(text, substitution_rate=0.4)

    # If no substitution happened, try clause shuffle as fallback
    if not changed:
        delimiters = [', and ', ', which ', ' because ', ' so that ', ' while ']
        for delim in delimiters:
            if delim in result:
                parts = result.split(delim, 1)
                result = parts[1].strip() + delim + parts[0].strip()
                break

    # Score should reflect high semantic similarity even if words differ
    score = random.uniform(8.0, 10.0)
    return result, score


# ---------------------------------------------------------------------------
# (B) Role Reversal Generator — subject and object are swapped
# Score: 1.0 – 2.5
# ---------------------------------------------------------------------------

# Full set of transitive relationship verbs for SVO detection
_REL_VERBS = [
    'manages', 'controls', 'handles', 'uses', 'calls', 'contains', 'extends',
    'overrides', 'stores', 'creates', 'runs', 'executes', 'provides', 'defines',
    'reads', 'writes', 'sends', 'receives', 'loads', 'imports', 'updates',
    'accesses', 'modifies', 'allocates', 'inherits', 'invokes', 'calls',
    'processes', 'generates', 'returns', 'requires', 'depends', 'supports',
    'implements', 'overloads', 'deletes', 'creates', 'destroys', 'owns',
]
_REL_VERB_RE = re.compile(
    r'^(.+?)\s+(' + '|'.join(_REL_VERBS) + r')\s+(.+)$', re.IGNORECASE
)

def generate_role_reversal(text):
    """
    Inverts the subject/object of a transitive relationship.
    'The OS manages hardware' → 'Hardware manages the OS'
    SEMANTICALLY WRONG — must score VERY LOW (0.5–1.5).
    """
    # Try regex SVO pattern first
    m = _REL_VERB_RE.match(text.strip())
    if m:
        subj = m.group(1).strip()
        verb = m.group(2).strip()
        obj  = m.group(3).strip()
        return f"{obj} {verb} {subj}", random.uniform(0.5, 1.5)

    # Try the existing helper
    swapped, success = _find_and_swap_subject_object(text)
    if success:
        return swapped, random.uniform(0.5, 1.5)

    # Hard fallback: swap first half and second half of sentence
    words = text.split()
    if len(words) >= 4:
        mid = len(words) // 2
        return ' '.join(words[mid:] + words[:mid]), random.uniform(0.5, 1.5)

    return 'incorrectly: ' + text, 0.5


# ---------------------------------------------------------------------------
# (C) Keyword Trap Generator — correct keywords, wrong meaning
# Score: 1.5 – 3.5
# ---------------------------------------------------------------------------

def generate_keyword_trap(text):
    """
    Creates text that shares keywords but is semantically wrong.
    Strategies: negation, wrong_verb, wrong_relationship, incorrect_modifier.
    """
    words = text.split()
    if len(words) < 3:
        return 'not ' + text, 1.5

    strategy = random.choice(['negation', 'wrong_verb', 'wrong_relationship', 'incorrect_modifier'])

    if strategy == 'negation':
        aux_verbs = {'is', 'are', 'was', 'were', 'does', 'do', 'can', 'will',
                     'has', 'have', 'manages', 'controls', 'handles', 'stores',
                     'provides', 'uses', 'creates', 'executes', 'returns'}
        for i, w in enumerate(words):
            if w.lower() in aux_verbs:
                words.insert(i + 1, 'not')
                return ' '.join(words), random.uniform(1.5, 3.0)
        return 'it is false that ' + text, 1.5

    elif strategy == 'wrong_verb':
        wrong_verbs = {
            'manages': 'ignores',   'controls': 'disrupts', 'handles': 'avoids',
            'stores':  'deletes',   'creates':  'destroys', 'uses':    'rejects',
            'allows':  'prevents',  'provides': 'withholds','executes':'aborts',
            'runs':    'stops',     'returns':  'discards', 'contains':'excludes',
            'reads':   'corrupts',  'writes':   'erases',   'loads':   'unloads',
        }
        new_words = []
        replaced = False
        for word in words:
            clean_w = re.sub(r'\W', '', word.lower())
            if clean_w in wrong_verbs and not replaced:
                new_words.append(word.lower().replace(clean_w, wrong_verbs[clean_w]))
                replaced = True
            else:
                new_words.append(word)
        if replaced:
            return ' '.join(new_words), random.uniform(1.5, 3.0)

    elif strategy == 'wrong_relationship':
        # Use SVO pattern and INVERT it — same as role reversal but labeled as trap
        m = _REL_VERB_RE.match(text.strip())
        if m:
            subj, verb, obj = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            return f'{obj} {verb} {subj}', random.uniform(1.0, 2.5)
        # Fallback: swap halves
        mid = len(words) // 2
        return ' '.join(words[mid:] + words[:mid]), random.uniform(1.0, 2.5)

    # Fallback: append incorrect qualifier
    qualifiers = [
        ' but this definition is incorrect.',
        ' which is actually the opposite of how it works.',
        ' however this is wrong in practice.',
    ]
    return text + random.choice(qualifiers), random.uniform(2.0, 3.5)


# ---------------------------------------------------------------------------
# (D) Semantic Contrast Pair — subtle single-concept difference
# Score: 2.0 – 4.0
# ---------------------------------------------------------------------------

def generate_semantic_contrast(text):
    """
    Makes a subtle meaning difference that changes correctness.
    Example: 'OS manages hardware' → 'OS manages software' (wrong object)
    """
    words = text.split()

    # Swap one protected/technical word with a wrong technical word
    tech_swaps = {
        'hardware': 'software', 'software': 'hardware',
        'compile': 'runtime',   'runtime': 'compile-time',
        'static': 'dynamic',    'dynamic': 'static',
        'public': 'private',    'private': 'public',
        'heap': 'stack',        'stack': 'heap',
        'synchronous': 'asynchronous', 'asynchronous': 'synchronous',
        'parent': 'child',      'child': 'parent',
        'client': 'server',     'server': 'client',
        'abstract': 'concrete', 'concrete': 'abstract',
        'primary': 'secondary', 'secondary': 'primary',
        'read': 'write',        'write': 'read',
        'input': 'output',      'output': 'input',
        'increment': 'decrement', 'decrement': 'increment',
    }
    new_words = []
    swapped = False
    for word in words:
        clean_w = re.sub(r'\W', '', word.lower())
        if clean_w in tech_swaps and not swapped and random.random() < 0.8:
            new_words.append(word.lower().replace(clean_w, tech_swaps[clean_w]))
            swapped = True
        else:
            new_words.append(word)

    if swapped:
        return ' '.join(new_words), random.uniform(2.0, 4.0)

    # Fallback: introduce wrong scope
    return text + ' only in specific cases that are usually not applicable.', random.uniform(2.5, 4.0)


# ---------------------------------------------------------------------------
# (E) Partial Answer Generator — incomplete but not wrong
# Score: 4.0 – 7.0
# ---------------------------------------------------------------------------

def generate_partial_answer(text):
    """
    Removes a meaningful portion of the answer.
    Scores reflect how much of the core meaning is retained.
    """
    words = text.split()
    if not words:
        return '', 4.0
    if len(words) <= 3:
        return words[0], 4.0

    # Remove 35%–60% of the tail (preserves the start = core definition)
    keep_ratio = random.uniform(0.4, 0.65)
    keep_n = max(2, int(len(words) * keep_ratio))
    partial = ' '.join(words[:keep_n])

    # Score proportional to how much was kept
    score = 4.0 + (keep_ratio * 4.5)   # maps [0.4, 0.65] → [5.8, 6.9]
    return partial, round(min(score, 7.0), 2)


# ---------------------------------------------------------------------------
# (F) Hard Negative Generator — answer to a different but lexically similar question
# Score: 0.0 – 2.0
# ---------------------------------------------------------------------------

def _compute_overlap(text_a, text_b):
    """Simple token-level Jaccard overlap."""
    words_a = set(re.sub(r'\W', ' ', text_a.lower()).split())
    words_b = set(re.sub(r'\W', ' ', text_b.lower()).split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


# ---------------------------------------------------------------------------
# Main Dataset Preparation
# ---------------------------------------------------------------------------

def prepare_augmented_dataset(csv_path):
    """
    Builds a high-quality labeled dataset with balanced semantic categories.

    Per-question sample count:
        Exact match        × 2  → score 9.5–10.0
        Paraphrase         × 5  → score 8.0–10.0
        Partial            × 3  → score 4.0–7.0
        Role reversal      × 3  → score 1.0–2.5
        Keyword trap       × 4  → score 1.5–3.5
        Semantic contrast  × 3  → score 2.0–4.0
        Hard negative      × 3  → score 0.0–2.0
        Easy negative      × 2  → score 0.0–1.0
    """
    df = pd.read_csv(csv_path)
    df['question'] = df['question'].apply(clean_text)
    df['answer']   = df['answer'].apply(clean_text)
    df = df.dropna(subset=['question', 'answer'])
    df = df[df['answer'].str.len() > 5].reset_index(drop=True)

    all_samples = []

    for idx, row in df.iterrows():
        q   = row['question']
        ref = row['answer']

        # (A) Exact match
        for _ in range(2):
            all_samples.append({'question': q, 'reference_answer': ref,
                                'user_answer': ref, 'score': random.uniform(9.5, 10.0)})

        # (B) Paraphrase ×5
        for _ in range(5):
            para, s = generate_paraphrase(ref)
            if para.strip() and para.strip() != ref:
                all_samples.append({'question': q, 'reference_answer': ref,
                                    'user_answer': para, 'score': s})

        # (C) Partial ×3 — capped score at 6.0
        for _ in range(3):
            part, s = generate_partial_answer(ref)
            s = min(s, 6.0)   # ensure partials don't bleed into paraphrase range
            if part.strip():
                all_samples.append({'question': q, 'reference_answer': ref,
                                    'user_answer': part, 'score': s})

        # (D) Role reversal ×8 — HIGHEST PRIORITY: model must learn this is WRONG
        for _ in range(8):
            rev, s = generate_role_reversal(ref)
            # Force score to [0.5, 1.5] — very clear negative signal
            s = random.uniform(0.5, 1.5)
            all_samples.append({'question': q, 'reference_answer': ref,
                                'user_answer': rev, 'score': s})

        # (E) Keyword trap ×7
        for _ in range(7):
            trap, s = generate_keyword_trap(ref)
            all_samples.append({'question': q, 'reference_answer': ref,
                                'user_answer': trap, 'score': s})

        # (F) Semantic contrast ×3
        for _ in range(3):
            contrast, s = generate_semantic_contrast(ref)
            all_samples.append({'question': q, 'reference_answer': ref,
                                'user_answer': contrast, 'score': s})

        # (G) Hard negatives — answer to a different question (high overlap)
        others = df.drop(idx)
        # Find top-3 most lexically similar OTHER answers (distractors)
        overlaps = others['answer'].apply(lambda a: _compute_overlap(ref, a))
        top_neg_indices = overlaps.nlargest(min(3, len(others))).index
        for nidx in top_neg_indices:
            all_samples.append({
                'question': q, 'reference_answer': ref,
                'user_answer': others.loc[nidx, 'answer'],
                'score': random.uniform(0.0, 2.0)
            })

        # (H) Easy negatives — answer from a completely different question
        remaining = df.drop(top_neg_indices.tolist() + [idx], errors='ignore')
        easy_negs = remaining.sample(min(2, len(remaining)))
        for _, neg_row in easy_negs.iterrows():
            all_samples.append({
                'question': q, 'reference_answer': ref,
                'user_answer': neg_row['answer'],
                'score': random.uniform(0.0, 1.0)
            })

    labeled_data = pd.DataFrame(all_samples)
    labeled_data = labeled_data.dropna(subset=['user_answer'])
    labeled_data = labeled_data[labeled_data['user_answer'].str.strip().str.len() > 2]
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)

    # Print distribution summary
    buckets = {
        'Low (0-3)':   len(labeled_data[labeled_data['score'] < 3]),
        'Mid (3-7)':   len(labeled_data[(labeled_data['score'] >= 3) & (labeled_data['score'] < 7)]),
        'High (7-10)': len(labeled_data[labeled_data['score'] >= 7]),
    }
    print(f"Dataset: {len(labeled_data)} total samples")
    for k, v in buckets.items():
        print(f"  {k}: {v} ({100*v//len(labeled_data)}%)")

    return labeled_data
