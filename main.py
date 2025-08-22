#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
import gradio as gr
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from lib.cam_calib import CalibrationPattern, estimate_pose
from lib.hand_eye_calib import hand_eye_calibration, quaternion_to_rotation_matrix
from threading import Lock
import moveit_commander
from geometry_msgs.msg import Pose
import os
import json
from datetime import datetime

class CalibrationUI:
    def __init__(self):
        rospy.init_node('calibration_ui', anonymous=True)
        self.bridge = CvBridge()
        self.lock = Lock()
        self.rgb_image = None
        self.depth_image = None
        
        # Initialize MoveIt
        self.robot = moveit_commander.RobotCommander()
        self.scene = moveit_commander.PlanningSceneInterface()
        self.group_name = "manipulator"  # Change this to your robot's group name
        self.move_group = moveit_commander.MoveGroupCommander(self.group_name)
        
        # Initialize calibration pattern
        self.pattern = CalibrationPattern('charuco', board_size_x=7, board_size_y=5,
                                          square_length=0.04, marker_length=0.02)
        
        # Camera matrix and distortion coefficients (you need to set these based on your camera calibration)
        self.camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.dist_coeffs = np.array([k1, k2, p1, p2, k3])

        # ROS Subscribers
        rospy.Subscriber("/camera/color/image_raw", Image, self.rgb_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)

        # Calibration data
        self.calibration_data = []
        self.robot_poses = []
        self.marker_poses = []
        self.calibration_mode = "eye_in_hand"  # Default mode

    def rgb_callback(self, data):
        with self.lock:
            self.rgb_image = self.bridge.imgmsg_to_cv2(data, "bgr8")

    def depth_callback(self, data):
        with self.lock:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, "passthrough")

    def get_current_images(self):
        with self.lock:
            return self.rgb_image.copy() if self.rgb_image is not None else np.zeros((480, 640, 3), dtype=np.uint8), \
                   self.depth_image.copy() if self.depth_image is not None else np.zeros((480, 640), dtype=np.uint16)

    def get_current_pose(self):
        return self.move_group.get_current_pose().pose

    def pose_to_string(self, pose):
        return f"Position: X: {pose.position.x:.3f}, Y: {pose.position.y:.3f}, Z: {pose.position.z:.3f}\n" \
               f"Orientation: X: {pose.orientation.x:.3f}, Y: {pose.orientation.y:.3f}, " \
               f"Z: {pose.orientation.z:.3f}, W: {pose.orientation.w:.3f}"

    def capture_and_detect(self):
        rgb, depth = self.get_current_images()
        
        try:
            # Detect pattern
            corners = self.pattern.detect_pattern(rgb)
            
            if corners is None:
                return rgb, depth, "Failed to detect calibration pattern", "Capture failed", ""
            
            # Draw detected corners
            cv2.aruco.drawDetectedCornersCharuco(rgb, corners)
            
            # Estimate pose
            rvec, tvec = estimate_pose(rgb, self.pattern, self.camera_matrix, self.dist_coeffs)
            
            if rvec is None or tvec is None:
                return rgb, depth, "Failed to estimate pattern pose", "Capture failed", ""
            
            # Draw axis
            cv2.drawFrameAxes(rgb, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.1)
        
            # Get current robot pose
            current_pose = self.get_current_pose()
            pose_str = self.pose_to_string(current_pose)
            
            # Save calibration data
            self.save_calibration_data(rgb, depth, corners, rvec, tvec, current_pose)
            
            # Run optimization
            error = self.run_optimization()
            
            return rgb, depth, pose_str, f"Capture successful. Current error: {error:.6f}", f"Optimization error: {error:.6f}"
        except Exception as e:
            return rgb, depth, f"Error: {str(e)}", "Capture failed", ""

    def save_calibration_data(self, rgb, depth, corners, rvec, tvec, robot_pose):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"calibration_data_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        
        # Save images
        cv2.imwrite(os.path.join(save_dir, f"rgb_{timestamp}.png"), rgb)
        cv2.imwrite(os.path.join(save_dir, f"depth_{timestamp}.png"), depth)
        
        # Save calibration data
        data = {
            "timestamp": timestamp,
            "corners": corners.tolist() if corners is not None else None,
            "rvec": rvec.tolist() if rvec is not None else None,
            "tvec": tvec.tolist() if tvec is not None else None,
            "robot_pose": {
                "position": {k: getattr(robot_pose.position, k) for k in "xyz"},
                "orientation": {k: getattr(robot_pose.orientation, k) for k in "xyzw"}
            }
        }
        
        with open(os.path.join(save_dir, f"data_{timestamp}.json"), 'w') as f:
            json.dump(data, f, indent=2)
        
        self.calibration_data.append(data)
        
        # Add poses for hand-eye calibration
        robot_matrix = np.eye(4)
        robot_matrix[:3, :3] = quaternion_to_rotation_matrix([robot_pose.orientation.x, robot_pose.orientation.y, 
                                                              robot_pose.orientation.z, robot_pose.orientation.w])
        robot_matrix[:3, 3] = [robot_pose.position.x, robot_pose.position.y, robot_pose.position.z]
        self.robot_poses.append(robot_matrix)
        
        marker_matrix = np.eye(4)
        marker_matrix[:3, :3] = cv2.Rodrigues(rvec)[0]
        marker_matrix[:3, 3] = tvec.ravel()
        self.marker_poses.append(marker_matrix)

    def run_optimization(self):
        if len(self.robot_poses) < 2:
            return float('inf')  # Not enough data for optimization
        
        R, t = hand_eye_calibration(self.robot_poses, self.marker_poses, method=self.calibration_mode)
        
        # Calculate error (you might want to implement a more sophisticated error metric)
        error = np.linalg.norm(t)  # Simple translation error
        return error

    def finish_calibration(self):
        if len(self.robot_poses) < 2:
            return "Not enough data for calibration. Capture at least 2 poses."
        
        R, t = hand_eye_calibration(self.robot_poses, self.marker_poses, method=self.calibration_mode)
        error = self.run_optimization()
        
        # Save final calibration results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"calibration_result_{self.calibration_mode}_{timestamp}.json"
        result = {
            "rotation_matrix": R.tolist(),
            "translation_vector": t.ravel().tolist(),
            "error": error,
            "calibration_mode": self.calibration_mode,
            "timestamp": timestamp
        }
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        return f"Calibration finished. Results saved to {filename}. Final error: {error:.6f}"

    def set_calibration_mode(self, mode):
        if mode in ["eye_in_hand", "eye_to_hand"]:
            self.calibration_mode = mode
            return f"Calibration mode set to {mode}"
        else:
            return "Invalid calibration mode. Choose 'eye_in_hand' or 'eye_to_hand'."

    def ui(self):
        with gr.Blocks() as demo:
            with gr.Row():
                with gr.Column():
                    rgb_image = gr.Image(label="RGB Stream")
                    capture_button = gr.Button("Capture")
                with gr.Column():
                    depth_image = gr.Image(label="Depth Stream")
                    robot_pose = gr.Textbox(label="Current Robot Pose")
            
            status = gr.Textbox(label="Status")
            optimization_error = gr.Textbox(label="Optimization Error")
            
            mode_dropdown = gr.Dropdown(["eye_in_hand", "eye_to_hand"], label="Calibration Mode")
            set_mode_button = gr.Button("Set Calibration Mode")
            
            finish_button = gr.Button("Finish Calibration")
            
            capture_button.click(self.capture_and_detect, 
                                 outputs=[rgb_image, depth_image, robot_pose, status, optimization_error])
            set_mode_button.click(self.set_calibration_mode, inputs=[mode_dropdown], outputs=status)
            finish_button.click(self.finish_calibration, outputs=status)

        return demo

    def run(self, server_name, server_port):
        def update_streams():
            rgb, depth = self.get_current_images()
            return rgb, depth

        demo = self.ui()
        demo.queue()
        demo.launch(prevent_thread_lock=True, server_name=server_name, server_port=server_port)

        while not rospy.is_shutdown():
            rgb, depth = update_streams()
            demo.update(value=[rgb, depth], inputs=[rgb, depth])
            rospy.sleep(0.1)

if __name__ == "__main__":
    try:
        ui = CalibrationUI()
        ui.run(server_name="0.0.0.0", server_port=8081)
    except rospy.ROSInterruptException:
        pass