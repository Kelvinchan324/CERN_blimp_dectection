### This file is used to capture the photos for the dataset for the object detection model ###
### Written by: Kelvin Chan ###
### With referece to https://github.com/nicknochnack/TFODCourse ###

# importing the libraries
import cv2 # opencv 2
import uuid
import os
import time 

#-----------------Capturing the images for the dataset (Change here) -----------------#
# Defining the labels and the number
labels = ['blimp'] #The class of object
number_images = 20 #how many photos are taken for each class
wait_time = 5 #time to wait before capturing the photo
photo_capture_time = 2 #time to wait before capturing the next photo
image_path = os.path.join('dataset', 'images', 'collected_images') # Setting the folder path to store images
#------------------------------------------------------------------------------------#


#check if the path exists, if not then create one
if not os.path.exists(image_path): # if  the path doesnot exist
    if os.name == 'posix': # posix is the os name for linux machines
        os.mkdir -p (image_path)
    if os.name == 'nt': # nt  is the os name for windows machine
        os.mkdir (image_path)

#creating different label folders for storing images for different labels using a for loop
for label in labels:
    path = os.path.join (image_path, label)
    if not os.path.exists (path):
        os.mkdir (path)
        
        # capturing photos for all classes
for label in labels:
    capture = cv2.VideoCapture(0) #capturing photo using the camera (connects to camera)
    print ('Collecting image for {}'.format(label))
    time.sleep(wait_time)

    #capture all the photos for the labels (loop through all)
    for image_index in range (number_images):
        print ('Collect image {}'.format (image_index))
        ret, frame = capture.read() #reading from cv2 captures
        image_name = os.path.join(image_path,label,label + '.' + '{}.jpg'.format(str(uuid.uuid1()))) #naming of the images with different uuid

        cv2.imwrite(image_name,frame)
        cv2.imshow('frame', frame)

        time.sleep(photo_capture_time) #wait for some time before capturing

        if cv2.waitKey(1) & 0xFF == ord('q'): #if click 'q' on the keyboard, the capture stops
            break
    
    cv2.destroyAllWindows() # Close the window after capturing all images for a label

capture.release()
cv2.destroyAllWindows()