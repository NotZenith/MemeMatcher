import numpy as np
from config import Config

class SimilarityEngine:
    def __init__(self):
        self.history = []
        self.buffer_size = 5

    def find_best_match(self, user_features, meme_database):
        if not user_features: return None, 0.0
        best_idx, best_score = -1, 0.0
        for i, meme_faces in enumerate(meme_database):
            score = max(self._calc(user_features, mf) for mf in meme_faces)
            if score > best_score:
                best_score, best_idx = score, i
        
        # Simple history smoothing
        self.history.append(best_idx)
        if len(self.history) > self.buffer_size: self.history.pop(0)
        
        if self.history.count(best_idx) > (self.buffer_size // 2):
            return best_idx, best_score
        return None, 0.0

    def _calc(self, f1, f2):
        v1 = np.array([f1.get(k, 0) for k in Config.FEATURE_KEYS])
        v2 = np.array([f2.get(k, 0) for k in Config.FEATURE_KEYS])
        return float(np.sum(Config.FEATURE_WEIGHTS * np.exp(-np.abs(v1 - v2) * Config.FEATURE_FACTORS)))
