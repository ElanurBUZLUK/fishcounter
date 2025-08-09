# utils/box_utils.py
import numpy as np
import supervision as sv

def adjust_detections(
    detections: sv.Detections,
    shrink_ratio: float = 1.0,
    expand_top: float = 1.0
) -> sv.Detections:
    """
    Kutuları merkezden shrink_ratio oranında küçültür,
    üst kısmı expand_top oranında uzatır.
    """
    xyxy = detections.xyxy.copy()  # (N,4)
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    cx = xyxy[:, 0] + w / 2
    cy = xyxy[:, 1] + h / 2

    # Yarı genişlik, yarı yükseklik
    nw = (w * shrink_ratio) / 2
    nh = (h * shrink_ratio) / 2

    # Yeni koordinatlar
    x1 = cx - nw
    x2 = cx + nw
    y1 = cy - nh * expand_top  # üstü uzat
    y2 = cy + nh

    new_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # Orijinal confidence ve class_id/ tracker_id dizilerini koru
    confs     = detections.confidence
    class_ids = getattr(detections, "class_id", None)
    track_ids = getattr(detections, "tracker_id", None)

    # Yeni Detections objesi oluştur
    return sv.Detections(
        xyxy=new_xyxy,
        confidence=confs,
        class_id=class_ids,
        tracker_id=track_ids
    )
