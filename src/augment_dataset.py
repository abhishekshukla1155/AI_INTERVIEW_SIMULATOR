import random
import re
import pandas as pd
import nltk
from nltk.corpus import wordnet

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Keep periods as they are crucial for sentence boundaries in Transformers
    text = re.sub(r'[^\w\s\.]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_synonyms(word):
    # Technical keywords to NOT replace
    technical_keywords = {'java', 'python', 'sql', 'os', 'hardware', 'software', 'resource', 'memory', 'cpu', 'constructor', 'method', 'class', 'object'}
    if word.lower() in technical_keywords:
        return []
    
    synonyms = set()
    for syn in wordnet.synsets(word):
        for l in syn.lemmas():
            name = l.name().replace('_', ' ')
            if name.lower() != word.lower() and len(name.split()) == 1:
                synonyms.add(name)
    return list(synonyms)

def generate_paraphrase(text):
    """Aggressive structural shuffle + synonyms. Score: 8.5 - 10.0"""
    words = text.split()
    if not words: return text, 10.0
    
    # Randomly drop some non-technical words to simulate natural brevity
    if random.random() < 0.3 and len(words) > 5:
        idx = random.randint(0, len(words)-1)
        if words[idx].lower() not in {'java', 'os', 'hardware'}:
            words.pop(idx)
            text = " ".join(words)

    # Choice 1: Synonym replacement
    if random.random() < 0.4:
        new_words = []
        for word in words:
            clean_w = re.sub(r'\W', '', word)
            if len(clean_w) > 3 and random.random() < 0.2:
                syns = get_synonyms(clean_w)
                if syns:
                    new_words.append(word.replace(clean_w, random.choice(syns)))
                    continue
            new_words.append(word)
        text = " ".join(new_words)
    
    # Choice 2: Structural shuffle (swap clauses)
    parts = re.split(r',| and | because | while | which ', text)
    if len(parts) > 1:
        random.shuffle(parts)
        text = " ".join(parts).strip()
            
    return text, random.uniform(8.5, 10.0)

def generate_keyword_trap(text):
    """Score: 1.0 - 3.0"""
    words = text.split()
    if len(words) < 3: return "not " + text, 1.0
    
    choice = random.choice(['negation', 'reversal', 'scramble'])
    
    if choice == 'negation':
        aux_verbs = ['is', 'are', 'was', 'were', 'does', 'do', 'can', 'will', 'has', 'have']
        for i, w in enumerate(words):
            if w.lower() in aux_verbs:
                words.insert(i + 1, "not")
                return " ".join(words), random.uniform(1.0, 2.5)
        return "it is false that " + text, 1.0
        
    elif choice == 'reversal':
        # Swap subject and object (if more than 5 words)
        if len(words) > 5:
            mid = len(words) // 2
            return " ".join(words[mid:] + words[:mid]), 2.0
            
    # Scramble
    scrambled = words[:]
    random.shuffle(scrambled)
    return " ".join(scrambled), random.uniform(1.0, 2.0)

def generate_partial(text):
    words = text.split()
    if len(words) <= 3: return words[0] if words else "", 4.0
    keep = int(len(words) * random.uniform(0.3, 0.6))
    return " ".join(words[:keep]), random.uniform(4.0, 6.0)

def prepare_augmented_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df['question'] = df['question'].apply(clean_text)
    df['answer'] = df['answer'].apply(clean_text)
    
    all_samples = []
    
    for _, row in df.iterrows():
        q, ref = row['question'], row['answer']
        
        # 1. Exact (x2)
        for _ in range(2):
            all_samples.append({'question': q, 'reference_answer': ref, 'user_answer': ref, 'score': random.uniform(9.5, 10.0)})
        
        # 2. Paraphrases (x4)
        for _ in range(4):
            para, s = generate_paraphrase(ref)
            all_samples.append({'question': q, 'reference_answer': ref, 'user_answer': para, 'score': s})
            
        # 3. Partials (x3)
        for _ in range(3):
            part, s = generate_partial(ref)
            all_samples.append({'question': q, 'reference_answer': ref, 'user_answer': part, 'score': s})
            
        # 4. Traps (x4)
        for _ in range(4):
            trap, s = generate_keyword_trap(ref)
            all_samples.append({'question': q, 'reference_answer': ref, 'user_answer': trap, 'score': s})
            
        # 5. Easy Negatives (x3)
        others = df[df['question'] != q].sample(min(3, len(df)-1))
        for _, o_row in others.iterrows():
            all_samples.append({'question': q, 'reference_answer': ref, 'user_answer': o_row['answer'], 'score': random.uniform(0.0, 1.5)})

    labeled_data = pd.DataFrame(all_samples)
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Final Augmented Dataset: {len(labeled_data)} samples.")
    return labeled_data
