import re, math, hashlib, torch

class NameTokenizer:
    def __init__(self, hash_buckets: int = 10000):
        self.hash_buckets = hash_buckets

    @staticmethod
    def _split(name: str):
        # Split by '-' and lowercase
        toks = [t.strip().lower() for t in name.split('-') if t.strip()]
        return toks

    def _hash(self, tok: str):
        return int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.hash_buckets

    def tokenize(self, name: str):
        toks = self._split(name)
        idxs = torch.tensor([self._hash(t) for t in toks], dtype=torch.long)
        return idxs