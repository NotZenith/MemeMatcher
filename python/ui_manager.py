import cv2
import numpy as np

class UIManager:
    @staticmethod
    def draw_overlay(frame, meme_img, name, score):
        h, w = frame.shape[:2]
        meme_resized = cv2.resize(meme_img, (int(meme_img.shape[1] * (h / meme_img.shape[0])), h))
        new_w = meme_resized.shape[1]
        
        display = np.zeros((h, w + new_w, 3), dtype=np.uint8)
        display[:, :w] = frame
        display[:, w:w + new_w] = meme_resized
        
        # Simple overlay
        cv2.putText(display, f"Match: {name} ({int(score)})", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return display
