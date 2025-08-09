from ultralytics import YOLO
import supervision as sv

class FishTracker:
    def __init__(self, model_path: str, conf: float = 0.5, batch_size: int = 20):
        self.model      = YOLO(model_path)
        self.tracker    = sv.ByteTrack()
        self.conf       = conf
        self.batch_size = batch_size

    def detect_frames(self, frames: list):
        detections = []
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i+self.batch_size]
            results = self.model.predict(batch, conf=self.conf, stream=False)
            detections += results
        return detections

    def get_object_tracks(self, frames: list):
        detections = self.detect_frames(frames)
        tracks = []
        for det in detections:
            sup_dets = sv.Detections.from_ultralytics(det)
            tracked = self.tracker.update_with_detections(sup_dets)

            frame_dict = {}
            for bbox, tid in zip(tracked.xyxy, tracked.tracker_id):
                frame_dict[int(tid)] = {"bbox": bbox.tolist()}
            tracks.append(frame_dict)

        return tracks
