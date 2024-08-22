from ultralytics import YOLO
import cv2
import cvzone
import math
import numpy as np
import torch

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Webcam video settings
# !!! Please config the camera matrix and parameters you are using !!!#
P1 = np.array([[5.010e+03, 0.000e+00, 3.600e+02, 0.000e+00],
               [0.000e+00, 5.010e+03, 6.400e+02, 0.000e+00],
               [0.000e+00, 0.000e+00, 1.000e+00, 0.000e+00]])
P2 = np.array([[5.037e+03, -9.611e+01, -1.756e+03, 4.284e+03],
               [2.148e+02, 5.354e+03, 1.918e+02, 8.945e+02],
               [3.925e-01, 7.092e-02, 9.169e-01, 4.930e-01]])

# Webcam video inputs
#cap1 = cv2.VideoCapture(0)  # First camera
#cap1.set(3, 1280)
#cap1.set(4, 720)
#cap2 = cv2.VideoCapture(1)  # Second camera (for triangulation)
#cap2.set(3, 1280)
#cap2.set(4, 720)

# Video inputs
cap1 = cv2.VideoCapture("./videos/CERN_blimp02.MOV")
cap2 = cv2.VideoCapture("./videos/CERN_blimp02.MOV")


# Detection using the model (weights)
model1 = YOLO("../runs/detect/train (new_blimp_600_100_54)/weights/best.pt")  # Choose Model here
model2 = YOLO("../runs/detect/train (new_blimp_600_100_54)/weights/best.pt")

device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Use GPU if there is any, if not then CPU
model1.to(device)  # Change to GPU or CPU
model2.to(device)

print(f"Device: {model1.device}")  # Check if you are using CPU or GPU

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')


# Function to update the 3D plot in real-time
def update_plot_3d(x, y, z):
    ax.clear()
    ax.scatter(x, y, z, c='r', marker='o')  # Plotting the 3D points
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')


# Define the class names
classNames = ["blimp"]

# Running real-time detection code
while True:
    # !!! Please choose the camera you are using !!!#
    success1, img1 = cap1.read()
    success2, img2 = cap2.read()
    results1 = model1(img1, stream=True)
    results2 = model2(img2, stream=True)

    # Example lists to store detected points
    points1 = []
    points2 = []

    for r1, r2 in zip(results1, results2):
        boxes1 = r1.boxes
        boxes2 = r2.boxes

        for box1, box2 in zip(boxes1, boxes2):
            x1_1, y1_1, x2_1, y2_1 = map(int, box1.xyxy[0])
            x1_2, y1_2, x2_2, y2_2 = map(int, box2.xyxy[0])
            w_1, h_1 = x2_1 - x1_1, y2_1 - y1_1
            w_2, h_2 = x2_2 - x1_2, y2_2 - y1_2

            # Displaying the confidence file on top of the class box
            conf_1 = math.ceil(box1.conf[0] * 100) / 100
            conf_2 = math.ceil(box2.conf[0] * 100) / 100
            # Displaying the class name on top of the class box
            cls_1 = int(box1.cls[0])
            cls_2 = int(box2.cls[0])
            # Display detection
            cvzone.cornerRect(img1, (x1_1, y1_1, w_1, h_1))
            cvzone.putTextRect(img1, f'{classNames[cls_1]}{conf_1},| x:{(x1_1 + w_1 / 2)} y:{(y1_1 + h_1 / 2)}',
                               (max(60, x1_1), max(35, y1_1)), scale=1, thickness=1)

            cvzone.cornerRect(img2, (x1_2, y1_2, w_2, h_2))
            cvzone.putTextRect(img2, f'{classNames[cls_2]}{conf_2},| x:{(x1_2 + w_2 / 2)} y:{(y1_2 + h_2 / 2)}',
                               (max(60, x1_2), max(35, y1_2)), scale=1, thickness=1)

            center1 = (x1_1 + w_1 / 2), (y1_1 + h_1 / 2)
            center2 = (x1_2 + w_2 / 2), (y1_2 + h_2 / 2)
            points1.append(center1)
            points2.append(center2)

    # Triangulate points
    if points1 and points2:
        X = cv2.triangulatePoints(P1, P2, np.array(points1).T, np.array(points2).T)
        X /= X[3]  # Convert from homogeneous to Cartesian coordinates
        print("Triangulated 3D points:", X.T)

        # Figure title
        plt.title('3D plot of triangulated points')
         
        # Extract X, Y, Z coordinates
        x_coord = X[0]
        y_coord = X[1]
        z_coord = X[2]

        # Update the 3D plot with the new coordinates
        update_plot_3d(x_coord, y_coord, z_coord)
        plt.pause(0.001)  # Pause to allow the plot to update

    cv2.imshow("blimp detection cam1", img1)
    cv2.imshow("blimp detection cam2", img2)
    cv2.waitKey(1)

plt.show()