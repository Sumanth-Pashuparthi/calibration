#!/usr/bin/bash

# Place this file in your workspace's src folder

# Install usb_cam ROS2 package
sudo apt-get install ros-${ROS_DISTRO}-usb-cam

# Install apriltag_ros ROS2 package
git clone https://github.com/christianrauch/apriltag_ros
cd ..
colcon build --packages-select apriltag_ros

# Install rqt for viewing image
sudo apt install ros-${ROS_DISTRO}-rqt*

