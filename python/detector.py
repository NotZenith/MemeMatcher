import cv2
import numpy as np
import mediapipe as mp
import os
import subprocess
from config import Config
from indices import LandmarkIndices

class LandmarkDetector:
    def __init__(self, face_model_path, hand_model_path):
        self.face_model_path = self._verify_model(face_model_path, Config.FACE_MODEL_URL)
        self.hand_model_path = self._verify_model(hand_model_path, Config.HAND_MODEL_URL)
        
        self.face_mesh_video = self._init_face_landmarker(video_mode=True)
        self.hand_detector_video = self._init_hand_landmarker(video_mode=True)
        self.face_mesh_image = self._init_face_landmarker(video_mode=False)
        self.hand_detector_image = self._init_hand_landmarker(video_mode=False)

    def _verify_model(self, model_path, url):
        if not os.path.exists(model_path):
            print(f"Downloading {model_path}...")
            subprocess.run(['curl', '-L', url, '-o', model_path], check=True, capture_output=True)
        return model_path

    def _init_face_landmarker(self, video_mode=True):
        mode = mp.tasks.vision.RunningMode.VIDEO if video_mode else mp.tasks.vision.RunningMode.IMAGE
        return mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.face_model_path),
                running_mode=mode,
                num_faces=1 if video_mode else 6,
                min_face_detection_confidence=0.5 if video_mode else 0.3
            )
        )

    def _init_hand_landmarker(self, video_mode=True):
        mode = mp.tasks.vision.RunningMode.VIDEO if video_mode else mp.tasks.vision.RunningMode.IMAGE
        return mp.tasks.vision.HandLandmarker.create_from_options(
            mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.hand_model_path),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=0.3
            )
        )

    def extract_features(self, image, frame_timestamp=None, is_static=False):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        if is_static:
            face_res = self.face_mesh_image.detect(mp_image)
            hand_res = self.hand_detector_image.detect(mp_image)
            if not face_res.face_landmarks: return []
            return [self._compute_features(np.array([[l.x, l.y] for l in landmarks]), hand_res) 
                    for landmarks in face_res.face_landmarks]
        else:
            face_res = self.face_mesh_video.detect_for_video(mp_image, frame_timestamp)
            hand_res = self.hand_detector_video.detect_for_video(mp_image, frame_timestamp)
            if not face_res.face_landmarks: return None
            return self._compute_features(np.array([[l.x, l.y] for l in face_res.face_landmarks[0]]), hand_res)

    def _compute_features(self, landmark_array, hand_res):
        def ear(upper, lower):
            vert = np.linalg.norm(landmark_array[upper] - landmark_array[lower], axis=1).mean()
            horiz = np.linalg.norm(landmark_array[upper[0]] - landmark_array[upper[-1]])
            return vert / (horiz + 1e-6)

        left_ear = ear(LandmarkIndices.LEFT_EYE_UPPER, LandmarkIndices.LEFT_EYE_LOWER)
        right_ear = ear(LandmarkIndices.RIGHT_EYE_UPPER, LandmarkIndices.RIGHT_EYE_LOWER)
        avg_ear = (left_ear + right_ear) / 2.0

        mouth_top, mouth_bottom = landmark_array[13], landmark_array[14]
        mouth_width = np.linalg.norm(landmark_array[61] - landmark_array[291])
        mouth_ar = np.linalg.norm(mouth_top - mouth_bottom) / (mouth_width + 1e-6)
        mouth_width_ratio = np.linalg.norm(landmark_array[78] - landmark_array[308]) / (mouth_width + 1e-6)

        num_hands = len(hand_res.hand_landmarks) if hand_res.hand_landmarks else 0
        hand_raised = 0.0
        if num_hands > 0:
            face_center = landmark_array[:, 1].mean()
            face_top = landmark_array[:, 1].min()
            for hand in hand_res.hand_landmarks:
                if hand[12].y < face_center + 0.2 or hand[0].y < face_top + 0.3:
                    hand_raised = 1.0
                    break

        return {
            'eye_openness': avg_ear, 'eyes_symmetry': abs(left_ear - right_ear),
            'mouth_openness': mouth_ar, 'mouth_width_ratio': mouth_width_ratio,
            'mouth_elevation': landmark_array[LandmarkIndices.NOSE_TIP][1] - (landmark_array[61][1] + landmark_array[291][1]) / 2.0,
            'eyebrow_height': (landmark_array[LandmarkIndices.LEFT_EYE_UPPER][:, 1].mean() - landmark_array[LandmarkIndices.LEFT_EYEBROW][:, 1].mean() + 
                              landmark_array[LandmarkIndices.RIGHT_EYE_UPPER][:, 1].mean() - landmark_array[LandmarkIndices.RIGHT_EYEBROW][:, 1].mean()) / 2.0,
            'num_hands': num_hands, 'hand_raised': hand_raised,
            'surprise_score': avg_ear * 10, 'smile_score': mouth_width_ratio * (1.0 - mouth_ar),
            'cheers_score': mouth_width_ratio * (1.0 - mouth_ar) * hand_raised
        }
