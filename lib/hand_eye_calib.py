import cv2
import numpy as np

def rodrigues_to_matrix(rvec):
    return cv2.Rodrigues(rvec)[0]

def hand_eye_calibration(robot_poses, marker_poses, method='eye_in_hand'):
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    
    for robot_pose, marker_pose in zip(robot_poses, marker_poses):
        R_gripper2base.append(robot_pose[:3, :3])
        t_gripper2base.append(robot_pose[:3, 3])
        
        R_target2cam.append(marker_pose[:3, :3])
        t_target2cam.append(marker_pose[:3, 3])
    
    if method == 'eye_in_hand':
        R, t = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
            method=cv2.CALIB_HAND_EYE_PARK
        )
    else:  # eye_to_hand
        R, t = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
            method=cv2.CALIB_HAND_EYE_TSAI
        )
    
    return R, t

def quaternion_to_rotation_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])