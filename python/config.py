import numpy as np

class Config:
    # Feature keys and weights
    FEATURE_KEYS = [
        'surprise_score', 'smile_score', 'concern_score', 'cheers_score',
        'hand_raised', 'num_hands', 'eye_openness', 'eyes_symmetry',
        'mouth_openness', 'mouth_width_ratio', 'mouth_elevation',
        'eyebrow_height', 'brow_symmetry'
    ]
    
    FEATURE_WEIGHTS = np.array([25, 20, 20, 30, 25, 15, 20, 10, 25, 20, 15, 20, 10])
    FEATURE_FACTORS = np.array([10, 10, 10, 10, 15, 15, 5, 5, 5, 5, 5, 5, 5])
    
    # UI Constants
    MEME_HEIGHT = 480
    MIN_DISPLAY_TIME = 1.2
    FADE_DURATION = 0.6
    FRAME_SKIP = 4
    
    # Model URLs
    FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
