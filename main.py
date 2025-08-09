import argparse, cv2
import config
from video_utils import read_video, save_video
from tracker.fish_tracker import FishTracker
from counter.fish_counter import FishCounter
from annotator.fish_annotator import FishAnnotator

def parse_args():
    p = argparse.ArgumentParser(description="Aquarium Fish Tracking")
    p.add_argument('--input_video',
                   default=config.get("video.input_path"),
                   help="Path to input video")
    p.add_argument('--output_video',
                   default=config.get("video.output_path"),
                   help="Path to output video")
    return p.parse_args()

def main():
    args = parse_args()
    frames = read_video(args.input_video)

    tracker = FishTracker(
        config.get("model.path"),
        conf=config.get("model.confidence_threshold", 0.5)
    )
    tracks = tracker.get_object_tracks(frames)

    
    counter = FishCounter(
        collision_cooldown=30,  
        freeze_threshold=2,     
        min_track_length=20      
    )
    annotator = FishAnnotator()

    out_frames = []
    for frame_idx, (frame, track_dict) in enumerate(zip(frames, tracks)):
        counter.update(track_dict)
        ann = annotator.annotate(frame, track_dict)

        for cz in counter.collision_zones:
            x1, y1, x2, y2 = map(int, cz)
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(ann, "COLLISION", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        status = "FREEZE" if counter.freeze_counting else "COUNTING"
        status_color = (0, 0, 255) if counter.freeze_counting else (0, 255, 0)
        
        cv2.rectangle(ann, (5, 5), (350, 90), (0, 0, 0), -1)
        cv2.putText(ann, f"Total fish: {counter.get_total()}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(ann, f"Status: {status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(ann, f"Active tracks: {len(track_dict)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.putText(ann, f"Frame: {frame_idx}", (frame.shape[1]-150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        out_frames.append(ann)

    save_video(out_frames, args.output_video,
               fps=config.get("video.fps", 24))

    if config.get("app.show_window", True):
        for f in out_frames:
            cv2.imshow("Fish Tracking", f)
            if cv2.waitKey(1) == 27:  # ESC tuşu
                break
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()