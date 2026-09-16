# `pipeline.visualizer`

Source: [`pipeline/visualizer.py`](../../pipeline/visualizer.py)

visualizer.py — Draw annotation overlays on video frames.

Provides OpenCV drawing helpers for each pipeline stage.

## `draw_hand_landmarks(frame, landmarks: list, colour=_GREEN, radius: int=4)`

Draw hand keypoints and skeleton on *frame* in-place.

## `draw_arm_skeleton(frame, keypoints: list, colour=_BLUE, thickness: int=2)`

Draw arm skeleton from YOLO pose keypoints.

## `draw_depth_heatmap(depth_array, alpha: float=0.5)`

Return a BGR heatmap frame from a depth array.

## `draw_quality_hud(frame, score: float, frame_id: Optional[int]=None)`

Overlay a quality score badge in the top-right corner.

## `open_video_writer(out_path: Path, fps: float, width: int, height: int)`

Return an open cv2.VideoWriter for the given path and dimensions.
