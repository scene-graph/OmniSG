"""Open-vocabulary label matcher (OmniSG-Design.md §8.1).

Predicted label="man" vs GT "person" should not count as wrong. Modes:
  closed — strict string equality (lowercase/whitespace normalization only; for closed-vocab benchmark protocols)
  exact  — string equality after normalization (with naive singular/plural handling)
  synset — WordNet synset/lemma overlap (default; auto-downgrades to exact when the corpus is missing, and records it)
  soft   — sentence embedding cosine similarity ≥ threshold (needs sentence-transformers)
The report must state the mode actually used (matcher.mode / matcher.notes).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional


def _normalize(label: str) -> str:
    return " ".join((label or "").lower().strip().split())


def _naive_singular(word: str) -> str:
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith("ss"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


class LabelMatcher:
    def __init__(self, mode: str = "synset", soft_threshold: float = 0.9):
        self.requested_mode = mode
        self.mode = mode
        self.soft_threshold = soft_threshold
        self.notes: list[str] = []
        self._wordnet = None
        self._embedder = None
        if mode == "synset":
            self._wordnet = self._init_wordnet()
            if self._wordnet is None:
                self.mode = "exact"
                self.notes.append("WordNet corpus unavailable; synset mode downgraded to exact")
        elif mode == "soft":
            self._embedder = self._init_embedder()
            if self._embedder is None:
                raise RuntimeError(
                    "soft matching needs sentence-transformers: pip install sentence-transformers; "
                    "or use --match synset / exact instead")

    # ---------------------------------------------------------------- backends
    @staticmethod
    def _init_wordnet():
        try:
            import nltk
            from nltk.corpus import wordnet

            try:
                wordnet.synsets("test")
            except LookupError:
                nltk.download("wordnet", quiet=True)
                wordnet.synsets("test")  # second check; raises LookupError if it still fails
            return wordnet
        except Exception:
            return None

    @staticmethod
    def _init_embedder():
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            return None

    # ---------------------------------------------------------------- matching
    def match(self, a: Optional[str], b: Optional[str]) -> bool:
        na, nb = _normalize(a), _normalize(b)
        if not na or not nb:
            return False
        if na == nb:
            return True
        if self.mode == "closed":
            return False  # closed-vocab: strict equality, no leniency at all
        if _naive_singular(na) == _naive_singular(nb):
            return True
        if self.mode == "synset":
            return self._synset_match(na, nb)
        if self.mode == "soft":
            return self._soft_match(na, nb)
        return False

    def _synset_match(self, a: str, b: str) -> bool:
        """Synset overlap, or one side is a hypernym of the other within 2 hops (man→adult→person).
        Directional ancestor check, to avoid mismatching siblings like cat/dog that share a hypernym."""
        syn_a, anc_a = self._synsets(a)
        syn_b, anc_b = self._synsets(b)
        return bool((syn_a & syn_b) or (syn_a & anc_b) or (syn_b & anc_a))

    @lru_cache(maxsize=4096)
    def _synsets(self, phrase: str) -> tuple[frozenset, frozenset]:
        """Returns (set of synset names, set of hypernym names within 2 hops)."""
        wn = self._wordnet
        keys, ancestors = set(), set()
        # whole phrase + trailing head word ("young girl" → also look up "girl")
        candidates = [phrase.replace(" ", "_")]
        if " " in phrase:
            candidates.append(phrase.split()[-1])
        for cand in candidates:
            lemma = wn.morphy(cand) or cand
            for syn in wn.synsets(lemma, pos=wn.NOUN):
                keys.add(syn.name())
                for h1 in syn.hypernyms() + syn.instance_hypernyms():
                    ancestors.add(h1.name())
                    for h2 in h1.hypernyms() + h1.instance_hypernyms():
                        ancestors.add(h2.name())
        return frozenset(keys), frozenset(ancestors)

    def _soft_match(self, a: str, b: str) -> bool:
        import numpy as np

        va, vb = self._embedder.encode([a, b], normalize_embeddings=True)
        return float(np.dot(va, vb)) >= self.soft_threshold
