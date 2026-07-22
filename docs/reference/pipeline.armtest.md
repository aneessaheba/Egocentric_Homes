# `pipeline.armtest`

Source: [`pipeline/armtest.py`](../../pipeline/armtest.py)

## `estimate_arm_length(left_wrist: np.ndarray, right_wrist: np.ndarray, left_hand: np.ndarray, right_hand: np.ndarray, depth_map: Optional[np.ndarray]=None) -> Tuple[float, float]`

Estimate the length of both arms from wrist to hand.

Parameters:
-----------
left_wrist : np.ndarray
    3D coordinates of the left wrist [x, y, z]
right_wrist : np.ndarray
    3D coordinates of the right wrist [x, y, z]
left_hand : np.ndarray
    3D coordinates of the left hand center [x, y, z]
right_hand : np.ndarray
    3D coordinates of the right hand center [x, y, z]
depth_map : np.ndarray, optional
    Depth map for 3D distance calculation

Returns:
--------
Tuple[float, float]
    (left_arm_length, right_arm_length) in meters

## `calculate_arm_length(wrist: np.ndarray, hand: np.ndarray, depth_map: Optional[np.ndarray]=None) -> float`

Calculate the 3D Euclidean distance between wrist and hand.

Parameters:
-----------
wrist : np.ndarray
    3D coordinates of the wrist [x, y, z]
hand : np.ndarray
    3D coordinates of the hand center [x, y, z]
depth_map : np.ndarray, optional
    Depth map for 3D distance calculation

Returns:
--------
float
    Arm length in meters

## `check_arm_visibility(left_hand_mask: np.ndarray, right_hand_mask: np.ndarray, image: np.ndarray, threshold: float=0.5) -> Tuple[bool, bool]`

Check if arms are visible in the image based on hand mask continuity.

Parameters:
-----------
left_hand_mask : np.ndarray
    Binary mask for left hand
right_hand_mask : np.ndarray
    Binary mask for right hand
image : np.ndarray
    RGB image
threshold : float
    Threshold for visibility check (0-1)

Returns:
--------
Tuple[bool, bool]
    (left_arm_visible, right_arm_visible)

## `check_hand_continuity(hand_mask: np.ndarray, image: np.ndarray, threshold: float=0.5) -> bool`

Check if there is continuous hand mask from wrist to hand region.

Parameters:
-----------
hand_mask : np.ndarray
    Binary mask for hand
image : np.ndarray
    RGB image
threshold : float
    Threshold for continuity check

Returns:
--------
bool
    True if arm is considered visible

## `estimate_arm_angle(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float`

Estimate the angle of the arm at the elbow (shoulder-elbow-wrist).

Parameters:
-----------
shoulder : np.ndarray
    3D coordinates of the shoulder [x, y, z]
elbow : np.ndarray
    3D coordinates of the elbow [x, y, z]
wrist : np.ndarray
    3D coordinates of the wrist [x, y, z]

Returns:
--------
float
    Angle in degrees (0-180)

## `analyze_arm_posture(left_arm_length: float, right_arm_length: float, left_arm_angle: float, right_arm_angle: float, left_hand: np.ndarray, right_hand: np.ndarray, image_center: Tuple[int, int]) -> dict`

Analyze the overall posture of both arms.

Parameters:
-----------
left_arm_length : float
    Length of left arm in meters
right_arm_length : float
    Length of right arm in meters
left_arm_angle : float
    Angle of left arm at elbow
right_arm_angle : float
    Angle of right arm at elbow
left_hand : np.ndarray
    3D coordinates of left hand
right_hand : np.ndarray
    3D coordinates of right hand
image_center : Tuple[int, int]
    Center of the image [width, height]

Returns:
--------
dict
    Dictionary containing arm posture analysis
