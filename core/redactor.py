import cv2

class MiniGuardRedactor:
    
    def redact_frame(self, frame, persons, faces):
        result = frame.copy()
        for (x1, y1, x2, y2, track_id) in persons:
            result = self.gaussian_blur(result, x1, y1, x2, y2)
        for (x1, y1, x2, y2, track_id) in faces:
            result = self.pixelate(result, x1, y1, x2, y2)
        return result

    def gaussian_blur(self, frame, x1, y1, x2, y2, strength=51):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return frame
        region = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (strength, strength), 0)
        return frame

    def pixelate(self, frame, x1, y1, x2, y2, block_size=12):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return frame
        region = frame[y1:y2, x1:x2]
        h, w = region.shape[:2]
        if h < block_size or w < block_size:
            return self.gaussian_blur(frame, x1, y1, x2, y2)
        small = cv2.resize(region, (max(1, w // block_size), max(1, h // block_size)),
                           interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        frame[y1:y2, x1:x2] = pixelated
        return frame