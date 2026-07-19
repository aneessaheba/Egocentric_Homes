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
