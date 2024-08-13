# Reference : https://www.youtube.com/watch?v=WgPbbWmnXJ8
from ultralytics import YOLO
import cv2
import cvzone
import math
import torch

# Webcam video settings
cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set (4, 720)
# Import video settings
# cap = cv2.VideoCapture("./videos/CERN_blimp01.mp4") # Chnage the name here to import another video

# Video saving settings
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (1280, 720))  # Define the output video file

# Detection using the model (weights)
model = YOLO("../runs/detect/train(new_blimp_600_100_54)/weights/best.pt") # Choose Model here
device = 'cuda' if torch.cuda.is_available() else 'cpu' # Use GPU if there is any, if not then CPU
model.to(device) # Change to GPU or CPU
print(f"Device: {model.device}") # Check if you are using CPU or GPU

# Define the class names
classNames = ["blimp"]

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

            # Displaying the confidence file on top of the class box
            conf = math.ceil(box.conf[0]*100)/100
            # Displaying the class name on top of the class box
            cls = int (box.cls[0])

            # displaying the class box for cvzone
            cvzone.cornerRect(img, (x1, y1, w, h))
            
            # Text box settings and making sure it won't go out of screen
            # For webcam (x needs to be -640 as the full image x is 1280, y needs to be -360 as the full image y is 720)
            # This converts the origin (0,0) of the full image from the top left to the center 
            # cvzone.putTextRect(img, f'{classNames[cls]}{conf} | x:{(x1+w/2)-640} y:{(y1+h/2)-360}', (max(60, x1), max(35, y1)), scale=1,
            #                        thickness=1)
            
            # For video
            cvzone.putTextRect(img, f'{classNames[cls]}{conf} | x:{x1+w/2} y:{y1+h/2}', (max(60, x1), max(35, y1)), scale=1,
                                   thickness=1)
            print (f'{classNames[cls]}: at x: {x1+w/2}, y: {y1+h/2}')

    
    
    # Showing the video output
    cv2.imshow("blimp detection",img)
    cv2.waitKey(1)
    
    # For video saving
    #  # Write the frame to the output video
    # out.write(img)

    # cv2.imshow("blimp detection", img)
    # key = cv2.waitKey(1)

    # if key == ord('q'):
    #     break

# # For video saving 
# # Release video capture and writer
# cap.release()
# out.release()
# cv2.destroyAllWindows()
