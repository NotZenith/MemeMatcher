import json
import numpy as np
import os

class Config:
    _data = {}
    if os.path.exists("config.json"):
        with open("config.json", "r") as f:
            _data = json.load(f)
            
    FRAME_SKIP = _data.get("frame_skip", 4)
    MEME_HEIGHT = _data.get("meme_height", 480)
    MIN_DISPLAY_TIME = _data.get("min_display_time", 1.2)
    FEATURE_WEIGHTS = np.array(_data.get("weights", [25]*13))
    FEATURE_FACTORS = np.array(_data.get("factors", [10]*13))
    
    FEATURE_KEYS = [
        'surprise_score', 'smile_score', 'concern_score', 'cheers_score',
        'hand_raised', 'num_hands', 'eye_openness', 'eyes_symmetry',
        'mouth_openness', 'mouth_width_ratio', 'mouth_elevation',
        'eyebrow_height', 'brow_symmetry'
    ]
    FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
