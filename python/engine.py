import numpy as np
from config import Config

class SimilarityEngine:
    @staticmethod
    def compute_similarity(features1, features2):
        if not features1 or not features2: return 0.0
        vec1 = np.array([features1.get(k, 0) for k in Config.FEATURE_KEYS])
        vec2 = np.array([features2.get(k, 0) for k in Config.FEATURE_KEYS])
        diff = np.abs(vec1 - vec2)
        similarity = np.exp(-diff * Config.FEATURE_FACTORS)
        return float(np.sum(Config.FEATURE_WEIGHTS * similarity))

    def find_best_match(self, user_features, meme_database):
        if not user_features: return None, 0.0
        best_idx, best_score = -1, 0.0
        for i, meme_faces in enumerate(meme_database):
            score = max(self.compute_similarity(user_features, mf) for mf in meme_faces)
            if score > best_score:
                best_score, best_idx = score, i
        return best_idx, best_score
