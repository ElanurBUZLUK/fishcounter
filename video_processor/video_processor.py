import cv2
import time
import logging

logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self, input_path, output_path, frame_size, show_window=True, save_output=False):
        self.cap = cv2.VideoCapture(input_path)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video: {input_path}")
        self.frame_size = frame_size
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.show = show_window
        self.save = save_output
        self.out = None
        if self.save:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.out = cv2.VideoWriter(output_path, fourcc, self.fps, self.frame_size)
        self.frame_count = 0
        self.start_time = time.time()

    def stream(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            self.frame_count += 1
            yield cv2.resize(frame, self.frame_size)

    def display(self, frame):
        if self.show:
            elapsed = time.time() - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.2f}", (self.frame_size[0]-150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
            cv2.imshow("FishVision", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                self.close()
                exit(0)

    def write(self, frame):
        if self.save and self.out:
            self.out.write(frame)

    def close(self):
        self.cap.release()
        if self.out:
            self.out.release()
        cv2.destroyAllWindows()
