## All About Camera Calibration for Manipulators

Eye in Hand and Eye to Hand calibration are two important concepts in robotics and computer vision, particularly in systems that combine visual sensing with Robotic Manipulation.

<img src="../images/eye_in_hand_calib.png" width="300" height="200" alt="Eye in Hand Calibration">

1. Eye in Hand Calibration

    * Refers to setup where a camera is mounted directly on the robot's end effector (the hand of the robot/gripper).
    * Aim to determine the precise relationship between the camera's coordinate system and the coordinate system of the robot's end effector.
    * Useful for closeup, detailed views of the workspace.

<img src="../images/eye_to_hand_calib.png" width="300" height="200" alt="Eye to Hand Calibration">

2. Eye to Hand Calibration

    * In this setup, the camera is fixed in the workspace, separate from the robot arm.
    * Aim of the calibration to determine the transformation between the camera's coordinate system and the robot's base coordinate system.
    * Useful for wider view of the workspace --> Monitoring the entire workspace.

### Why it is needed ?

* Visual Servoing
* Object Manipulation
* Scene Understanding 

### Calibration Process:

Typically involves: 

1. Collecting data by moving robot to various poses
2. Capturing Images of a calibration Target (Usually a Checker board pattern or Aruco or Charuco)
3. Using algorithms to compute the necessary transformation

---

## Math:

### Eye in Hand

The goal is to find the transformation $T_{ce}$ between the camera frame (c) and the end-effector frame (e).
Let's define our transformations: 

$`T_{be}`$: transformation from robot base (b) to end-effector (e)

$`T_{bc}`$: transformation from robot base (b) to camera (c)

$`T_{ce}`$: transformation from camera (c) to end-effector (e) (this is what we want to find)

The relationship between these transformations is:

$`T_{bc} = T_{be} \cdot T_{ce}`$

We can rewrite this as:

$`T_{ce} = T_{be}^{-1} \cdot T_{bc}`$

To solve for $T_{ce}$, we need multiple observations. For each observation $i$:

$`T_{ce} = T_{be_i}^{-1} \cdot T_{bc_i}`$

We can solve this system of equations using methods like least squares optimization.
The transformation $T_{ce}$ is typically represented as a 4x4 matrix:

$`T_{ce} = \begin{bmatrix}
    R_{ce} & t_{ce} \
    0 & 1
    \end{bmatrix}`$

Where $`R_{ce}`$ is a 3x3 rotation matrix and $`t_{ce}`$ is a 3x1 translation vector.


## Eye to Hand 

The goal is to find the transformation $T_{bc}$ between the robot base frame (b) and the camera frame (c).
Let's define our transformations:

$`T_{be}`$: transformation from robot base (b) to end-effector (e)

$`T_{ce}`$: transformation from camera (c) to end-effector (e)

$`T_{bc}`$: transformation from robot base (b) to camera (c) (this is what we want to find)

The relationship between these transformations is:

$`T_{be} = T_{bc} \cdot T_{ce}`$

We can rewrite this as:

$`T_{bc} = T_{be} \cdot T_{ce}^{-1}`$

Again, we need multiple observations. For each observation $`i`$:

$`T_{bc} = T_{be_i} \cdot T_{ce_i}^{-1}`$

We can solve this system of equations using optimization techniques.

The transformation $T_{bc}$ is also typically represented as a 4x4 matrix:

$`T_{bc} = \begin{bmatrix}
R_{bc} & t_{bc} \
0 & 1
\end{bmatrix}`$

Where $`R_{bc}`$ is a 3x3 rotation matrix and $`t_{bc}`$ is a 3x1 translation vector.

---
## Solving the calibration Process

In practice, we often use nonlinear optimization techniques like the Levenberg-Marquardt algorithm to find the best-fit transformations that minimize the reprojection error across multiple observations.

For both calibration types, we collect multiple pairs of $`(T_{be}, T_{ce})`$ from different robot poses and marker observations. 

The optimization problem then becomes:

$`\min_{T_{bc}} \sum_{i} |T_{be_i} - T_{bc} \cdot T_{ce_i}|_F^2`$

for Eye to Hand calibration,

 or

$`\min_{T_{ce}} \sum_{i} |T_{bc_i} - T_{be_i} \cdot T_{ce}|_F^2`$

for Eye in Hand calibration, where $`|\cdot|_F`$ denotes the Frobenius norm.

---

## Guidelines / Suggestions :

The minimum number of poses needed for calibration depends on the specific calibration method and the degrees of freedom in the system. However, it's important to note that while there is a mathematical minimum, using more poses generally leads to more accurate and robust calibration results. Let's break this down:

### Theoretical Minimum:

For Eye-in-Hand or Eye-to-Hand calibration, the absolute mathematical minimum is 2 poses. This is because:

We need to solve for 
* 6 unknowns (3 for rotation, 3 for translation) 

Each pose provides 6 equations (3 for rotation, 3 for translation). So theoretically, 2 poses should provide enough information


### Practical Minimum:

In practice, using only the theoretical minimum number of poses is not recommended due to:

* Measurement errors
* Numerical instabilities
* Lack of redundancy to average out noise

Most calibration algorithms, including those in OpenCV, typically require a minimum of 3-4 poses to work reliably.

### Recommended Number:

For robust and accurate calibration, it's generally recommended to use:

* At least 10-20 poses for good results

* 30-50 poses for high-accuracy applications


### Best Practices:

When collecting poses for calibration, it's not just about the quantity but also the quality and distribution of poses. Here are some additional tips:

* Distribute poses across the entire workspace to ensure calibration is valid throughout.
* Include a variety of orientations to capture all possible angles.
* Ensure that the poses are not all collinear or coplanar, as this can lead to degeneracies in the solution.
* For each pose, make sure the calibration target is clearly visible and well-detected.
* If possible, include poses at different distances from the camera to capture any potential scale effects.