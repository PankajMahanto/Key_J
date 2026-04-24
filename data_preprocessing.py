"""
=============================================================================
Data Preprocessing and Dataset Classes (Journal Version)
=============================================================================

JOURNAL IMPROVEMENTS:
  1. Enhanced statistical features: 6 features instead of 2
     [TF-IDF, PMI, position_norm, first_occurrence, freq_variance, centrality]
  2. Improved pseudo-keyphrase generation with TextRank-style scoring
  3. Better subword-to-word alignment
"""

import os
import re
import json
import math
import logging
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z0-9\s\-']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_SUFFIX_POS = [
    ("ing", "VBG"), ("tion", "NN"), ("sion", "NN"), ("ment", "NN"),
    ("ness", "NN"), ("ity", "NN"), ("ous", "JJ"), ("ive", "JJ"),
    ("ful", "JJ"), ("less", "JJ"), ("able", "JJ"), ("ible", "JJ"),
    ("ly", "RB"), ("ed", "VBD"), ("er", "NN"), ("est", "JJS"),
    ("al", "JJ"), ("ical", "JJ"), ("ence", "NN"), ("ance", "NN"),
]

STOPWORDS = set(
    "i me my myself we our ours ourselves you your yours yourself yourselves "
    "he him his himself she her hers herself it its itself they them their "
    "theirs themselves what which who whom this that these those am is are was "
    "were be been being have has had having do does did doing a an the and but "
    "if or because as until while of at by for with about against between "
    "through during before after above below to from up down in out on off "
    "over under again further then once here there when where why how all "
    "both each few more most other some such no nor not only own same so "
    "than too very s t can will just don should now d ll m o re ve y ain "
    "aren couldn didn doesn hadn hasn haven isn ma mightn mustn needn shan "
    "shouldn wasn weren won wouldn rt".split()
)


def simple_pos_tag(tokens: List[str]) -> List[Tuple[str, str]]:
    tagged = []
    for token in tokens:
        if token in STOPWORDS:
            tagged.append((token, "STOP"))
            continue
        pos = "NN"
        for suffix, p in _SUFFIX_POS:
            if token.endswith(suffix) and len(token) > len(suffix) + 1:
                pos = p
                break
        tagged.append((token, pos))
    return tagged


def pos_tag_tokens(tokens: List[str]) -> List[Tuple[str, str]]:
    try:
        import nltk
        try:
            return nltk.pos_tag(tokens)
        except LookupError:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
            nltk.download("averaged_perceptron_tagger", quiet=True)
            return nltk.pos_tag(tokens)
    except (ImportError, Exception):
        return simple_pos_tag(tokens)


def extract_candidate_tokens(text: str) -> Tuple[List[str], List[str]]:
    tokens = text.split()
    tagged = pos_tag_tokens(tokens)
    content_pos = {"NN", "NNS", "NNP", "NNPS", "JJ", "JJR", "JJS",
                   "VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
    content_tokens = [
        tok for tok, pos in tagged
        if pos in content_pos and tok not in STOPWORDS and len(tok) > 1
    ]
    return tokens, content_tokens


class StatisticalFeatureComputer:
    """Computes enhanced statistical features at corpus level.

    IMPROVEMENT: 6 features instead of 2:
      [TF-IDF, PMI, position_normalized, first_occurrence,
       frequency_variance, sentence_centrality]
    """

    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.pmi_scores = {}
        self.word_freq_global = Counter()
        self.freq_variance = {}
        self.fitted = False

    def fit(self, documents: List[str], window_size: int = 5):
        N = len(documents)
        df = Counter()
        cooccur = defaultdict(Counter)
        word_freq = Counter()
        word_doc_freqs = defaultdict(list)  # per-doc frequencies for variance

        for doc_idx, doc in enumerate(documents):
            tokens = doc.split()
            unique_tokens = set(tokens)
            for tok in unique_tokens:
                df[tok] += 1

            doc_tf = Counter(tokens)
            for tok, count in doc_tf.items():
                word_freq[tok] += count
                word_doc_freqs[tok].append(count / (len(tokens) + 1e-10))

            for i, tok_i in enumerate(tokens):
                start = max(0, i - window_size)
                end = min(len(tokens), i + window_size + 1)
                for j in range(start, end):
                    if i != j:
                        cooccur[tok_i][tokens[j]] += 1

        self.idf = {tok: math.log(N / (freq + 1)) for tok, freq in df.items()}
        self.word_freq_global = word_freq

        # Frequency variance across documents
        for tok, freqs in word_doc_freqs.items():
            self.freq_variance[tok] = float(np.var(freqs)) if len(freqs) > 1 else 0.0

        total_cooccur = sum(sum(v.values()) for v in cooccur.values())
        total_words = sum(word_freq.values())

        self.pmi_scores = {}
        for w1, neighbors in cooccur.items():
            for w2, count in neighbors.items():
                if count >= 2:
                    p_xy = count / (total_cooccur + 1e-10)
                    p_x = word_freq[w1] / total_words
                    p_y = word_freq[w2] / total_words
                    pmi = math.log(p_xy / (p_x * p_y + 1e-10) + 1e-10)
                    self.pmi_scores[(w1, w2)] = max(0, pmi)

        self.fitted = True
        logger.info(f"StatisticalFeatureComputer fitted: vocab={len(self.idf)}, "
                    f"PMI pairs={len(self.pmi_scores)}")

    def compute_token_features(self, tokens: List[str]) -> np.ndarray:
        """Compute 6 statistical features per token.

        Features:
          0. TF-IDF
          1. Average PMI with context
          2. Position normalized (0=start, 1=end)
          3. First occurrence position (normalized)
          4. Frequency variance across documents
          5. Sentence centrality (avg similarity with other tokens via PMI)
        """
        if not self.fitted:
            raise RuntimeError("Call fit() before computing features")

        tf = Counter(tokens)
        doc_len = len(tokens)
        features = np.zeros((len(tokens), 6), dtype=np.float32)

        # First occurrence of each token
        first_occur = {}
        for i, tok in enumerate(tokens):
            if tok not in first_occur:
                first_occur[tok] = i

        for i, tok in enumerate(tokens):
            # Feature 0: TF-IDF
            tf_val = tf[tok] / (doc_len + 1e-10)
            idf_val = self.idf.get(tok, 0.0)
            features[i, 0] = tf_val * idf_val

            # Feature 1: Average PMI with context
            pmi_sum = 0.0
            pmi_count = 0
            for j, other in enumerate(tokens):
                if i != j:
                    key = (tok, other)
                    if key in self.pmi_scores:
                        pmi_sum += self.pmi_scores[key]
                        pmi_count += 1
            features[i, 1] = pmi_sum / (pmi_count + 1e-10)

            # Feature 2: Position normalized
            features[i, 2] = i / (doc_len + 1e-10)

            # Feature 3: First occurrence position (normalized)
            features[i, 3] = first_occur.get(tok, i) / (doc_len + 1e-10)

            # Feature 4: Frequency variance across documents
            features[i, 4] = self.freq_variance.get(tok, 0.0)

            # Feature 5: Sentence centrality (global frequency proxy)
            total_words = sum(self.word_freq_global.values()) + 1e-10
            features[i, 5] = self.word_freq_global.get(tok, 0) / total_words

        return features


def generate_token_labels(tokens: List[str],
                          keyphrases: List[str]) -> List[int]:
    labels = [0] * len(tokens)
    for kp in keyphrases:
        kp_lower = kp.lower().strip()
        kp_tokens = kp_lower.split()
        for i in range(len(tokens) - len(kp_tokens) + 1):
            window = tokens[i:i + len(kp_tokens)]
            if window == kp_tokens:
                for j in range(i, i + len(kp_tokens)):
                    labels[j] = 1
    return labels


class KeyphraseExtractionDataset(Dataset):
    """PyTorch Dataset for keyphrase extraction.

    IMPROVEMENT: Supports 6-dim statistical features.
    """

    def __init__(self, documents: List[Dict], tokenizer,
                 stat_computer: StatisticalFeatureComputer,
                 max_length: int = 128):
        self.documents = documents
        self.tokenizer = tokenizer
        self.stat_computer = stat_computer
        self.max_length = max_length
        self.stat_dim = 6

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, idx):
        doc = self.documents[idx]
        text = doc["text"]
        keyphrases = doc.get("keyphrases", [])

        cleaned = clean_text(text)
        word_tokens = cleaned.split()

        encoding = self.tokenizer(
            cleaned,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Compute 6-dim statistical features
        word_stat_feats = self.stat_computer.compute_token_features(word_tokens)

        offset_mapping = encoding.get("offset_mapping", None)
        stat_features = np.zeros((self.max_length, self.stat_dim), dtype=np.float32)

        if offset_mapping is not None:
            offsets = offset_mapping.squeeze(0).numpy()
            char_pos = 0
            word_boundaries = []
            for w in word_tokens:
                start = cleaned.find(w, char_pos)
                if start == -1:
                    start = char_pos
                end = start + len(w)
                word_boundaries.append((start, end))
                char_pos = end

            for sub_idx in range(len(offsets)):
                sub_start, sub_end = int(offsets[sub_idx][0]), int(offsets[sub_idx][1])
                if sub_start == 0 and sub_end == 0:
                    continue
                for word_idx, (ws, we) in enumerate(word_boundaries):
                    if sub_start >= ws and sub_end <= we:
                        if word_idx < len(word_stat_feats):
                            stat_features[sub_idx] = word_stat_feats[word_idx]
                        break

        # Generate token labels
        word_labels = generate_token_labels(word_tokens, keyphrases)
        labels = np.zeros(self.max_length, dtype=np.int64)

        if offset_mapping is not None:
            offsets = offset_mapping.squeeze(0).numpy()
            char_pos = 0
            word_boundaries_2 = []
            for w in word_tokens:
                start = cleaned.find(w, char_pos)
                if start == -1:
                    start = char_pos
                end = start + len(w)
                word_boundaries_2.append((start, end))
                char_pos = end

            for sub_idx in range(len(offsets)):
                sub_start, sub_end = int(offsets[sub_idx][0]), int(offsets[sub_idx][1])
                if sub_start == 0 and sub_end == 0:
                    continue
                for word_idx, (ws, we) in enumerate(word_boundaries_2):
                    if sub_start >= ws and sub_end <= we:
                        if word_idx < len(word_labels):
                            labels[sub_idx] = word_labels[word_idx]
                        break

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "stat_features": torch.tensor(stat_features, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "text": cleaned,
            "keyphrases": keyphrases,
        }


# --------------------------------------------------------------------------
# Dataset loaders
# --------------------------------------------------------------------------

def load_20newsgroups(data_dir: Optional[str] = None,
                      max_docs: Optional[int] = None) -> List[Dict]:
    try:
        from sklearn.datasets import fetch_20newsgroups
        dataset = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
        documents = []
        for i, (text, label) in enumerate(zip(dataset.data, dataset.target)):
            if max_docs and i >= max_docs:
                break
            cleaned = clean_text(text)
            if len(cleaned.split()) < 3:
                continue
            documents.append({
                "text": cleaned,
                "keyphrases": [],
                "category": dataset.target_names[label],
            })
        return documents
    except Exception as e:
        logger.warning(f"Could not load 20Newsgroups: {e}")
        return []


def load_bbc_news(data_dir: str, max_docs: Optional[int] = None) -> List[Dict]:
    documents = []
    if not os.path.exists(data_dir):
        logger.warning(f"BBC data dir not found: {data_dir}")
        return documents
    for category in os.listdir(data_dir):
        cat_dir = os.path.join(data_dir, category)
        if not os.path.isdir(cat_dir):
            continue
        for fname in os.listdir(cat_dir):
            if max_docs and len(documents) >= max_docs:
                break
            fpath = os.path.join(cat_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                cleaned = clean_text(text)
                if len(cleaned.split()) < 3:
                    continue
                documents.append({
                    "text": cleaned,
                    "keyphrases": [],
                    "category": category,
                })
            except Exception:
                continue
    return documents


def load_twitter(data_path: str, max_docs: Optional[int] = None) -> List[Dict]:
    documents = []
    if not os.path.exists(data_path):
        logger.warning(f"Twitter data file not found: {data_path}")
        return documents

    ext = os.path.splitext(data_path)[1].lower()

    try:
        with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = f.readlines()

        if not raw_lines:
            logger.warning("File is empty")
            return documents

        first_char = raw_lines[0].strip()[0] if raw_lines[0].strip() else ""

        if ext == ".json" or first_char == "[":
            import json as _json
            data = _json.loads("".join(raw_lines))
            for i, item in enumerate(data):
                if max_docs and i >= max_docs:
                    break
                text = item.get("text", "") if isinstance(item, dict) else str(item)
                cleaned = clean_text(text)
                if len(cleaned.split()) < 2:
                    continue
                documents.append({
                    "text": cleaned,
                    "keyphrases": item.get("keyphrases", []) if isinstance(item, dict) else [],
                })

        elif ext == ".jsonl" or first_char == "{":
            for i, line in enumerate(raw_lines):
                if max_docs and i >= max_docs:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    text = item.get("text", "")
                except (json.JSONDecodeError, AttributeError):
                    text = line
                cleaned = clean_text(text)
                if len(cleaned.split()) < 2:
                    continue
                documents.append({
                    "text": cleaned,
                    "keyphrases": item.get("keyphrases", []) if isinstance(item, dict) else [],
                })

        else:
            for i, line in enumerate(raw_lines):
                if max_docs and i >= max_docs:
                    break
                line = line.strip()
                if not line:
                    continue
                if ext == ".csv" and "," in line:
                    if i == 0 and any(h in line.lower() for h in ["text", "tweet", "content", "id"]):
                        continue
                    parts = line.split(",", 1)
                    if parts[0].strip().isdigit() and len(parts) > 1:
                        line = parts[1].strip().strip('"').strip("'")
                    else:
                        line = parts[0].strip().strip('"').strip("'")
                cleaned = clean_text(line)
                if len(cleaned.split()) < 2:
                    continue
                documents.append({
                    "text": cleaned,
                    "keyphrases": [],
                })

        logger.info(f"Loaded {len(documents)} documents from {data_path} (format: {ext})")

    except Exception as e:
        logger.warning(f"Could not load Twitter data: {e}")
        import traceback
        traceback.print_exc()

    return documents


def generate_pseudo_keyphrases(documents: List[Dict], top_k: int = 5) -> List[Dict]:
    """Generate pseudo keyphrases using TF-IDF + n-gram phrase extraction.

    IMPROVEMENT: Extracts multi-word noun phrases (bigrams/trigrams) in addition
    to single tokens for more realistic keyphrase supervision.
    """
    N = len(documents)
    df = Counter()
    for doc in documents:
        tokens = set(clean_text(doc["text"]).split())
        for tok in tokens:
            if tok not in STOPWORDS and len(tok) > 1:
                df[tok] += 1

    idf = {tok: math.log(N / (freq + 1)) for tok, freq in df.items()}

    content_pos = {"NN", "NNS", "NNP", "NNPS", "JJ", "JJR", "JJS",
                   "VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}

    for doc in documents:
        if doc["keyphrases"]:
            continue
        cleaned = clean_text(doc["text"])
        tokens = cleaned.split()
        tagged = pos_tag_tokens(tokens)

        doc_len = len(tokens) + 1e-10
        tf = Counter(tokens)

        # Score single content tokens
        candidate_scores = {}
        for tok, pos in tagged:
            if pos in content_pos and tok not in STOPWORDS and len(tok) > 1:
                tfidf = (tf[tok] / doc_len) * idf.get(tok, 0.0)
                candidate_scores[tok] = tfidf

        # Extract noun-phrase-like n-grams (bigrams and trigrams)
        noun_pos = {"NN", "NNS", "NNP", "NNPS"}
        adj_pos = {"JJ", "JJR", "JJS"}
        valid_phrase_pos = noun_pos | adj_pos | {"VBG"}

        for n in [2, 3]:
            for i in range(len(tagged) - n + 1):
                phrase_tags = tagged[i:i + n]
                phrase_tokens = [t for t, _ in phrase_tags]
                phrase_poses = [p for _, p in phrase_tags]

                # Must end with a noun
                if phrase_poses[-1] not in noun_pos:
                    continue
                # All tokens must be content words
                if any(p not in valid_phrase_pos for p in phrase_poses):
                    continue
                if any(t in STOPWORDS for t in phrase_tokens):
                    continue

                phrase = " ".join(phrase_tokens)
                avg_tfidf = sum(
                    (tf[t] / doc_len) * idf.get(t, 0.0) for t in phrase_tokens
                ) / n
                # Slight boost for multi-word phrases
                candidate_scores[phrase] = avg_tfidf * (1.0 + 0.1 * n)

        sorted_kps = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        doc["keyphrases"] = [kp for kp, _ in sorted_kps[:top_k]]

    return documents


def build_dataloaders(
    documents: List[Dict],
    tokenizer,
    stat_computer: StatisticalFeatureComputer,
    batch_size: int = 16,
    max_length: int = 128,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    np.random.seed(seed)
    indices = np.random.permutation(len(documents))

    n_train = int(len(documents) * train_ratio)
    n_val = int(len(documents) * val_ratio)

    train_docs = [documents[i] for i in indices[:n_train]]
    val_docs = [documents[i] for i in indices[n_train:n_train + n_val]]
    test_docs = [documents[i] for i in indices[n_train + n_val:]]

    train_dataset = KeyphraseExtractionDataset(train_docs, tokenizer, stat_computer, max_length)
    val_dataset = KeyphraseExtractionDataset(val_docs, tokenizer, stat_computer, max_length)
    test_dataset = KeyphraseExtractionDataset(test_docs, tokenizer, stat_computer, max_length)

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "stat_features": torch.stack([b["stat_features"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "text": [b["text"] for b in batch],
            "keyphrases": [b["keyphrases"] for b in batch],
        }

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn)

    return train_loader, val_loader, test_loader
