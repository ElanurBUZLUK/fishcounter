import cv2
import numpy as np
import supervision as sv
import random
import config

random.seed(config.get("app.seed", 42))

class FishAnnotator:
    """
    Draws bounding boxes & IDs on frames for tracked fish.
    """
    def __init__(self):
        palette = sv.ColorPalette.DEFAULT
        self.box_annot = sv.BoxAnnotator(thickness=2, color=palette.by_idx(0))

    def annotate(self, frame, tracked_dict):
        """
        Args:
            frame (np.ndarray): BGR görüntü.
            tracked_dict (dict): {track_id: {"bbox": [x1, y1, x2, y2]}, ...}

        Returns:
            np.ndarray: Üzerine kutular ve ID etiketleri çizilmiş görüntü.
        """
    
        if not tracked_dict:
            return frame

        ids    = list(tracked_dict.keys())
        bboxes = [tracked_dict[i]["bbox"] for i in ids]

        
        xyxy        = np.array(bboxes, dtype=float)               
        confidences = np.ones((len(ids),), dtype=float)         
        class_ids   = np.array(ids, dtype=int)                    

        dets = sv.Detections(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids
        )

       
        annotated = self.box_annot.annotate(frame, dets)

        
        for tid, bbox in zip(ids, bboxes):
            x1, y1, x2, y2 = map(int, bbox)
           
            cv2.putText(
                annotated,
                f"ID:{tid}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        return annotated
