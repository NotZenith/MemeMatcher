import cv2
import time
import pickle
import os
from pathlib import Path
from config import Config
from detector import LandmarkDetector
from engine import SimilarityEngine
from ui_manager import UIManager

class MemeMatcherApp:
    def __init__(self):
        self.detector = LandmarkDetector("face_landmarker.task", "hand_landmarker.task")
        self.engine = SimilarityEngine()
        self.memes, self.meme_features = [], []
        self._load_database()
        self.current_idx, self.last_change = None, 0
        self.prev_time = time.time()
        os.makedirs("matches", exist_ok=True)

    def _load_database(self):
        if os.path.exists("meme_features_cache.pkl"):
            with open("meme_features_cache.pkl", "rb") as f:
                self.memes, self.meme_features = pickle.load(f)
            return
        assets_path = Path("assets")
        for img_file in sorted(list(assets_path.glob("*.jpg")) + list(assets_path.glob("*.png"))):
            img = cv2.imread(str(img_file))
            if img is None: continue
            h, w = img.shape[:2]
            scale = Config.MEME_HEIGHT / h
            resized = cv2.resize(img, (int(w * scale), Config.MEME_HEIGHT))
            feats = self.detector.extract_features(resized, is_static=True)
            if feats:
                self.memes.append({'image': resized, 'name': img_file.stem.replace('_',' ').title()})
                self.meme_features.append(feats)
        with open("meme_features_cache.pkl", "wb") as f:
            pickle.dump((self.memes, self.meme_features), f)

    def run(self):
        cap = cv2.VideoCapture(0)
        frame_id = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            frame_id += 1
            curr_time = time.time()
            fps = 1 / max(1e-6, curr_time - self.prev_time)
            self.prev_time = curr_time
            
            if frame_id % Config.FRAME_SKIP == 0:
                user_feats = self.detector.extract_features(frame, int(curr_time*1000))
                idx, score = self.engine.find_best_match(user_feats, self.meme_features)
                if idx is not None and (curr_time - self.last_change > Config.MIN_DISPLAY_TIME):
                    self.current_idx, self.last_change = idx, curr_time

            display = frame
            if self.current_idx is not None:
                meme = self.memes[self.current_idx]
                display = UIManager.draw_overlay(frame, meme['image'], meme['name'], 85.0, fps)
            
            cv2.imshow("MemeMatcher", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') and self.current_idx is not None:
                fname = f"matches/match_{int(time.time())}.jpg"
                cv2.imwrite(fname, display)
                print(f"Saved snapshot to {fname}")
            if key == ord('q'): break
        cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    MemeMatcherApp().run()
