# Reference : https://www.youtube.com/watch?v=WgPbbWmnXJ8
from ultralytics import YOLO
import cv2
import cvzone
import math
import torch

# Webcam video settings
# cap = cv2.VideoCapture(0)
# cap.set(3,1280)
# cap.set (4, 720)
# Import video settings
# cap = cv2.VideoCapture("../example_videos/motorbikes-1.mp4") # Chnage the name here to import another video
cap = cv2.VideoCapture("../blimp_detection/videos/CERN_blimp01.mp4") # Chnage the name here to import another video

# Detection using the model (weights)
model = YOLO("../YOLO_weights/yolov8l.pt") # Choose Model here
device = 'cuda' if torch.cuda.is_available() else 'cpu' # Use GPU if there is any, if not then CPU
model.to(device) # Change to GPU or CPU
print(f"Device: {model.device}") # Check if you are using CPU or GPU

# Define the class names
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

# Running real-time detection code
while True:
    success, img = cap.read()
    results = model(img, stream=True)
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Finding the box x,y position, width and height
            x1,y1,x2,y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2) # Turning the tensor received into integers
            w, h = x2-x1, y2-y1

            # displaying the class fox for cv2
            # print(x1, y1, x2, y2)
            # cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # Displaying the confidence file on top of the class box
            conf = math.ceil(box.conf[0]*100)/100
            # Displaying the class name on top of the class box
            cls = int (box.cls[0])

            if classNames[cls] == "person":
                # displaying the class fox for cvzone
                cvzone.cornerRect(img, (x1, y1, w, h))
                # Text box settings and making sure it won't go out of screen
                cvzone.putTextRect(img, f'{classNames[cls]}{conf} | x:{x1+w/2} y:{y1+h/2}', (max(60, x1), max(35, y1)), scale=1,
                                   thickness=1)
                print (f'{classNames[cls]}: at x: {x1+w/2}, y: {y1+h/2}')


    # Showing the video output
    cv2.imshow("blimp detection",img)
    cv2.waitKey(1)
