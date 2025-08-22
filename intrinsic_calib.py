import cv2
import numpy as np
import gradio as gr
from lib.cam_calib import CalibrationPattern
import yaml
import os
from datetime import datetime

class IntrinsicCalibrationUI:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)  # Change this if your camera is not /dev/video0
        self.pattern = None
        self.calibration_images = []
        self.obj_points = []
        self.img_points = []

    def set_calibration_pattern(self, pattern_type, board_size_x, board_size_y, square_size):
        if pattern_type == "chessboard":
            self.pattern = CalibrationPattern('checkerboard', board_size=(board_size_x, board_size_y), square_size=square_size)
        elif pattern_type == "charuco":
            self.pattern = CalibrationPattern('charuco', board_size_x=board_size_x, board_size_y=board_size_y, square_length=square_size, marker_length=square_size*0.8)
        return f"Calibration pattern set to {pattern_type}"

    def capture_image(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, "Failed to capture image"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected = self.pattern.detect_pattern(frame)

        if detected is not None:
            if self.pattern.pattern_type == 'checkerboard':
                corners = detected
                cv2.drawChessboardCorners(frame, self.pattern.board_size, corners, True)
                self.obj_points.append(np.zeros((self.pattern.board_size[0] * self.pattern.board_size[1], 3), np.float32))
                self.obj_points[-1][:, :2] = np.mgrid[0:self.pattern.board_size[0], 0:self.pattern.board_size[1]].T.reshape(-1, 2) * self.pattern.square_size
                self.img_points.append(corners)
            else:  # charuco
                corners, ids = detected
                cv2.aruco.drawDetectedCornersCharuco(frame, corners, ids)
                self.obj_points.append(self.pattern.board.chessboardCorners[ids])
                self.img_points.append(corners)

            self.calibration_images.append(gray)
            return frame, f"Image captured. Total images: {len(self.calibration_images)}"
        else:
            return frame, "Pattern not detected. Try again."

    def calibrate_camera(self):
        if len(self.calibration_images) < 5:
            return "Not enough images. Capture at least 5 images."

        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(self.obj_points, self.img_points, self.calibration_images[0].shape[::-1], None, None)

        # Calculate reprojection error
        mean_error = 0
        for i in range(len(self.obj_points)):
            imgpoints2, _ = cv2.projectPoints(self.obj_points[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(self.img_points[i], imgpoints2, cv2.NORM_L2)/len(imgpoints2)
            mean_error += error

        total_error = mean_error/len(self.obj_points)

        # Save calibration results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"camera_calibration_{timestamp}.yaml"
        data = {
            'camera_matrix': mtx.tolist(),
            'dist_coeff': dist.tolist(),
            'reprojection_error': total_error
        }
        with open(filename, 'w') as f:
            yaml.dump(data, f)

        return f"Calibration complete. Results saved to {filename}. Reprojection error: {total_error}"

    def ui(self):
        with gr.Blocks() as demo:
            gr.Markdown("# Intrinsic Camera Calibration")
            with gr.Row():
                pattern_type = gr.Dropdown(["chessboard", "charuco"], label="Calibration Pattern")
                board_size_x = gr.Number(value=9, label="Board Width")
                board_size_y = gr.Number(value=6, label="Board Height")
                square_size = gr.Number(value=0.025, label="Square Size (m)")
            set_pattern_button = gr.Button("Set Calibration Pattern")
            pattern_status = gr.Textbox(label="Pattern Status")

            set_pattern_button.click(self.set_calibration_pattern, 
                                     inputs=[pattern_type, board_size_x, board_size_y, square_size],
                                     outputs=pattern_status)

            image_display = gr.Image(label="Camera Feed")
            capture_button = gr.Button("Capture Image")
            capture_status = gr.Textbox(label="Capture Status")

            capture_button.click(self.capture_image, 
                                 outputs=[image_display, capture_status])

            calibrate_button = gr.Button("Perform Calibration")
            calibration_result = gr.Textbox(label="Calibration Result")

            calibrate_button.click(self.calibrate_camera, 
                                   outputs=calibration_result)

        return demo

    def run(self, server_name, server_port):
        demo = self.ui()
        demo.queue()
        demo.launch(server_name=server_name, server_port=server_port)

        # Cleanup
        self.cap.release()

if __name__ == "__main__":
    ui = IntrinsicCalibrationUI()
    ui.run(server_name="0.0.0.0", server_port=8080)