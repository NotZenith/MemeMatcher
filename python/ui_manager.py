import cv2
import numpy as np

class UIManager:
    @staticmethod
    def draw_overlay(frame, meme_img, name, score, fps=0):
        h, w = frame.shape[:2]
        if meme_img is None:
            cv2.putText(frame, "NO FACE DETECTED", (50, h//2), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)
            return frame

        meme_resized = cv2.resize(meme_img, (int(meme_img.shape[1] * (h / meme_img.shape[0])), h))
        new_w = meme_resized.shape[1]
        display = np.zeros((h, w + new_w, 3), dtype=np.uint8)
        display[:, :w] = frame
        display[:, w:w + new_w] = meme_resized
        
        cv2.rectangle(display, (0, 0), (w + new_w, 60), (40, 40, 40), -1)
        cv2.putText(display, f"ZENITH MEME MATCHER", (20, 40), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
        
        info_x = w + 20
        cv2.putText(display, name.upper(), (info_x, 40), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)
        
        bar_w = int((score / 100.0) * (new_w - 40))
        cv2.rectangle(display, (w + 20, 45), (w + new_w - 20, 52), (100, 100, 100), -1)
        cv2.rectangle(display, (w + 20, 45), (w + 20 + bar_w, 52), (0, 255, 0), -1)
        
        cv2.putText(display, f"FPS: {int(fps)}", (w - 100, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        return display
