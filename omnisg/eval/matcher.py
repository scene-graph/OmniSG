"""开放词表标签匹配器（OmniSG-Design.md §8.1）。

预测 label="man" vs GT "person" 不应算错。三档模式：
  closed — 严格字符串相等（仅小写/空格规整；closed-vocab 基准协议用）
  exact  — 规整化后字符串相等（含朴素单复数处理）
  synset — WordNet 同义集/词元重叠（默认；语料缺失时自动降级 exact 并记录）
  soft   — sentence embedding 余弦相似度 ≥ 阈值（需 sentence-transformers）
报告中必须注明实际使用的模式（matcher.mode / matcher.notes）。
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
                wordnet.synsets("test")  # 二次验证，仍失败则抛 LookupError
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
            return False  # closed-vocab：严格相等，无任何宽容
        if _naive_singular(na) == _naive_singular(nb):
            return True
        if self.mode == "synset":
            return self._synset_match(na, nb)
        if self.mode == "soft":
            return self._soft_match(na, nb)
        return False

    def _synset_match(self, a: str, b: str) -> bool:
        """同义集重叠，或一方是另一方 2 跳内的上位词（man→adult→person）。
        方向性祖先判断，避免 cat/dog 这类共享上位的兄弟词误配。"""
        syn_a, anc_a = self._synsets(a)
        syn_b, anc_b = self._synsets(b)
        return bool((syn_a & syn_b) or (syn_a & anc_b) or (syn_b & anc_a))

    @lru_cache(maxsize=4096)
    def _synsets(self, phrase: str) -> tuple[frozenset, frozenset]:
        """返回 (同义集名集合, 2 跳内上位词名集合)。"""
        wn = self._wordnet
        keys, ancestors = set(), set()
        # 整短语 + 末位中心词（"young girl" → 也查 "girl"）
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
