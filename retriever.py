"""Two interchangeable cosine-similarity retrieval backends."""
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from ingest import Chunk

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

class Retriever:
    def __init__(self, chunks: list[Chunk], backend: str = 'tfidf'):
        if not chunks:
            raise ValueError('No chunks supplied.')
        self.chunks, self.backend = chunks, backend
        texts = [c.text for c in chunks]
        if backend == 'tfidf':
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm='l2', token_pattern=r'(?u)\b\w+\b')
            self.matrix = self.vectorizer.fit_transform(texts)
        elif backend == 'dense':
            import faiss
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            vectors = np.ascontiguousarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        else:
            raise ValueError('Unknown retrieval backend.')

    def search(self, question: str, k: int = 5) -> list[Hit]:
        if not question.strip() or k < 1:
            return []
        k = min(k, len(self.chunks))
        if self.backend == 'tfidf':
            q = self.vectorizer.transform([question])
            scores = (self.matrix @ q.T).toarray().ravel()
            ids = np.argsort(-scores, kind='stable')[:k]
            pairs = [(i, scores[i]) for i in ids]
        else:
            q = np.ascontiguousarray(self.model.encode([question], normalize_embeddings=True), dtype=np.float32)
            scores, ids = self.index.search(q, k)
            pairs = zip(ids[0], scores[0])
        return [Hit(self.chunks[int(i)], float(s)) for i, s in pairs if i >= 0 and s > 0]
