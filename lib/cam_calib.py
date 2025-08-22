import cv2
import numpy as np
from cv2 import aruco

class CalibrationPattern:
    def __init__(self, pattern_type, **kwargs):
        self.pattern_type = pattern_type
        if pattern_type == 'checkerboard':
            self.board_size = kwargs.get('board_size', (9, 6))
            self.square_size = kwargs.get('square_size', 0.025)
        elif pattern_type in ['aruco', 'charuco']:
            self.dictionary = aruco.Dictionary_get(kwargs.get('aruco_dict', aruco.DICT_6X6_250))
            if pattern_type == 'charuco':
                self.board = aruco.CharucoBoard_create(
                    kwargs.get('board_size_x', 7),
                    kwargs.get('board_size_y', 5),
                    kwargs.get('square_length', 0.04),
                    kwargs.get('marker_length', 0.02),
                    self.dictionary
                )
            else:
                self.board = aruco.GridBoard_create(
                    kwargs.get('board_size_x', 7),
                    kwargs.get('board_size_y', 5),
                    kwargs.get('marker_length', 0.04),
                    kwargs.get('marker_separation', 0.01),
                    self.dictionary
                )

    def detect_pattern(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.pattern_type == 'checkerboard':
            ret, corners = cv2.findChessboardCorners(gray, self.board_size, None)
            if ret:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                return corners
        elif self.pattern_type in ['aruco', 'charuco']:
            corners, ids, _ = aruco.detectMarkers(gray, self.dictionary)
            if len(corners) > 0:
                if self.pattern_type == 'charuco':
                    ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                        corners, ids, gray, self.board)
                    return charuco_corners, charuco_ids
                return corners, ids
        return None

def calibrate_camera(images, pattern):
    obj_points = []
    img_points = []
    for img in images:
        if pattern.pattern_type == 'checkerboard':
            corners = pattern.detect_pattern(img)
            if corners is not None:
                obj_points.append(np.zeros((pattern.board_size[0] * pattern.board_size[1], 3), np.float32))
                obj_points[-1][:, :2] = np.mgrid[0:pattern.board_size[0], 0:pattern.board_size[1]].T.reshape(-1, 2)
                obj_points[-1] *= pattern.square_size
                img_points.append(corners)
        elif pattern.pattern_type in ['aruco', 'charuco']:
            detected = pattern.detect_pattern(img)
            if detected is not None:
                corners, ids = detected
                if pattern.pattern_type == 'charuco':
                    obj_points.append(pattern.board.chessboardCorners[ids])
                    img_points.append(corners)
                else:
                    obj_points.append(pattern.board.objPoints[0])
                    img_points.append(corners[0])

    if img_points:
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, images[0].shape[:2][::-1], None, None)
        return mtx, dist
    return None, None

def estimate_pose(image, pattern, camera_matrix, dist_coeffs):
    if pattern.pattern_type == 'checkerboard':
        corners = pattern.detect_pattern(image)
        if corners is not None:
            obj_points = np.zeros((pattern.board_size[0] * pattern.board_size[1], 3), np.float32)
            obj_points[:, :2] = np.mgrid[0:pattern.board_size[0], 0:pattern.board_size[1]].T.reshape(-1, 2)
            obj_points *= pattern.square_size
            _, rvec, tvec = cv2.solvePnP(obj_points, corners, camera_matrix, dist_coeffs)
            return rvec, tvec
    elif pattern.pattern_type in ['aruco', 'charuco']:
        detected = pattern.detect_pattern(image)
        if detected is not None:
            corners, ids = detected
            if pattern.pattern_type == 'charuco':
                ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
                    corners, ids, pattern.board, camera_matrix, dist_coeffs)
            else:
                ret, rvec, tvec = aruco.estimatePoseBoard(
                    corners, ids, pattern.board, camera_matrix, dist_coeffs)
            if ret:
                return rvec, tvec
    return None, None