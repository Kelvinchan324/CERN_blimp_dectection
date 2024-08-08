# CERN_blimp_detection

This project aims to track the position of the CERN blimp from WINDRIDER inside the ALICE cavern using webcam object detection with YOLOv8.  
Result Videos: https://cernbox.cern.ch/s/EieIIwDQ6TYMoNk

## Installing applications to run the code  
I suggest you to run the python scripts using Pycharm and python notebooks with VS code  

### Installing Pycharm
Download PyCharm:  
    Go to the PyCharm download page on the JetBrains website: https://pycharm-community-edition.en.softonic.com/     
    Choose the edition Community (Professor verison are paid, do not mix them up) to install.    
    Download the installer for your operating system (Windows, macOS, Linux).  

Install PyCharm:  
    For Windows: Double-click the downloaded .exe file and follow the installation wizard.  
    For macOS: Open the downloaded .dmg file and drag the PyCharm app to your Applications folder.  
    For Linux: Extract the downloaded archive and run the ./bin/pycharm.sh script.  

Run PyCharm:  
    Launch PyCharm from your applications menu or by running the executable file.  

### Installing VS code
Download VSCode:  
    Go to the Visual Studio Code download page: https://code.visualstudio.com/download   
    Download the installer for your operating system (Windows, macOS, Linux).  

Install VSCode:  
    For Windows: Double-click the downloaded .exe file and follow the installation wizard.  
    For macOS: Open the downloaded .dmg file and drag the VSCode app to your Applications folder.  
    For Linux: Install using your package manager or by extracting the downloaded archive.  

Run VSCode:  
    Launch Visual Studio Code from your applications menu or by running the executable file.  

## Setting the enviroment 
1. git clone this repo to your local machine 
2. Open the project folder using Pycharm
3. Double click on "requirements.txt" to check what packages are required to install
4. Click on "Settings" under "File" tab at the top left corner (or use shortcut key Ctrl+Alt+S)
5. Click on "Python Interpreter" under "Project: objecct_detection_YOLO_2024"
6. You should see the Python Interpreter and all the packages installed on the right hand side of the window.
![alt text](Figures/image.png)
Figure 1: Windows of Python Interpreter Settings
7. I am using Python3.10 inside the vitrual environment
8. You can press the "+" tab to add packages and "-" to delete pacckages
9. Add all the packages inside the requirements.txt file
10. You should get all of the packages below, if you just add the ones you don't have (you will get a error of  no module if you lack some packages)

Here are the list of all packages I have:

| Package                   | Version    |
|---------------------------|------------|
| Jinja2                    | 3.1.3      |
| MarkupSafe                | 2.1.5      |
| PyQt5                     | 5.15.11    |
| PyQt5-Qt5                 | 5.15.2     |
| PyQt5-sip                 | 12.15.0    |
| PyYAML                    | 6.0.1      |
| antlr4-python3-runtime    | 4.9.3      |
| asttokens                 | 2.4.1      |
| certifi                   | 2024.7.4   |
| charset-normalizer        | 3.3.2      |
| colorama                  | 0.4.6      |
| comm                      | 0.2.2      |
| contourpy                 | 1.2.1      |
| cvzone                    | 1.5.6      |
| cycler                    | 0.12.1     |
| debugpy                   | 1.8.2      |
| decorator                 | 5.1.1      |
| exceptiongroup            | 1.2.2      |
| executing                 | 2.0.1      |
| filelock                  | 3.13.1     |
| filterpy                  | 1.4.5      |
| fonttools                 | 4.53.1     |
| fsspec                    | 2024.2.0   |
| hydra-core                | 1.3.2      |
| idna                      | 3.7        |
| imageio                   | 2.34.2     |
| ipykernel                 | 6.29.5     |
| ipython                   | 8.26.0     |
| jedi                      | 0.19.1     |
| jupyter-client            | 8.6.2      |
| jupyter-core              | 5.7.2      |
| kiwisolver                | 1.4.5      |
| lap                       | 0.4.0      |
| lxml                      | 5.2.2      |
| matplotlib                | 3.9.1      |
| matplotlib-inline         | 0.1.7      |
| mpmath                    | 1.3.0      |
| nest-asyncio              | 1.6.0      |
| networkx                  | 3.2.1      |
| numpy                     | 1.26.4     |
| omegaconf                 | 2.3.0      |
| opencv-python             | 4.10.0.84  |
| packaging                 | 24.1       |
| pandas                    | 2.2.2      |
| parso                     | 0.8.4      |
| pillow                    | 10.2.0     |
| pip                       | 22.3.1     |
| platformdirs              | 4.2.2      |
| prompt-toolkit            | 3.0.47     |
| psutil                    | 6.0.0      |
| pure-eval                 | 0.2.3      |
| py-cpuinfo                | 9.0.0      |
| pygments                  | 2.18.0     |
| pyparsing                 | 3.1.2      |
| python-dateutil           | 2.9.0.post0|
| pytz                      | 2024.1     |
| pywavelets                | 1.6.0      |
| pywin32                   | 306        |
| pyzmq                     | 26.0.3     |
| requests                  | 2.32.3     |
| scikit-image              | 0.19.3     |
| scipy                     | 1.14.0     |
| seaborn                   | 0.13.2     |
| setuptools                | 65.5.0     |
| six                       | 1.16.0     |
| stack-data                | 0.6.3      |
| sympy                     | 1.12       |
| tifffile                  | 2024.7.24  |
| torch                     | 2.4.0+cu124|
| torchaudio                | 2.4.0+cu124|
| torchvision               | 0.19.0+cu124|
| tornado                   | 6.4.1      |
| tqdm                      | 4.66.4     |
| traitlets                 | 5.14.3     |
| typing-extensions         | 4.9.0      |
| tzdata                    | 2024.1     |
| ultralytics               | 8.2.69     |
| ultralytics-thop          | 2.0.0      |
| urllib3                   | 2.2.2      |
| wcwidth                   | 0.2.13     |

## Image collection with webcam
I wrote a python script so that if we have a camera system in a room or inside the detector cavern, we can take photos of the blimp  automatically
Steps to follow:
1. Open "photo_capure.py" with either Pycharm or VS code
2. Modify the parameters to suit you case with the valuables below
![alt text](Figures/image-6.png)
Figure 2: Valuables for custom photo capturing
3. The script will take the photos for youo, check the output files 

## Image Labelling
You can label your images using either Label Studio (recommended) or LabelImg.

### Installing Label Studio (recommended) -- It is more userfriendly than labelImg
To install Label Studio, follow these steps:

1. Press "WIN+R" and search cmd on WIndows and press "ok" 
2. Open the command prompt in Windows
3. Install Label Studio using pip: type "pip install label-studio" in cmd
4. Type "label-studio" to start Label Studio
5. You should see the Label Studio Browser pop up
![alt text](Figures/image-1.png)
Figure 3: label studio GUI 
### Installing labelImg -- You can run directly with the python notebook
To install labelImg, follow these steps:

1. Open the "label_lauch.ipynb" notebook inside the folder with VS code
2. Run all cells
3. you should see the labelImg windows pop up
![alt text](Figures/image-2.png)
Figure 4:LabelImg GUI 
4. You can run only the last cell to open the software later

### Image labeling with label studio (recommended)
1. Click "Create" to create a new project
2. Name your project and click "save"
3. Then  you will need to import phootos into the project
4. Press "Import" and open all the photos for the project
![alt text](Figures/image-3.png)
Figure 5: Project view in label studio
5. You should see all the photos imported to the project, you can checck the status of the photos
6. Click on "Settings" then "Labeling interface" to setup the labeling environment
7. Choose "Browse Template" and find the labeling typr that suits the project. Boxes labeling in my case
8. Add the Label names (The class: blimp)
![alt text](Figures/image-5.png)
Figure 6: Labeling Interface setting
9. Click "Label All Tasks" to label the photos, label studio will open all the unlabeled tasks for you
![alt text](Figures/image-4.png)
Figure 7: Labeling windows in label studuio
10. Click the number that is assoitated with the class (1 for blimp)
11. Draw the bound box where you see the blimp or object is
12. Click "Submit" and move on to the next photo
13. Click "Export" and choose "YOLO" to get the label files as well as the image files

### Image labeling with labelImg
1. Run the last cell from the "labelImg_lanuch.ipynb" notebook if it was aleady installed
2. Click "Open Dir" and choose the folder where you stored the photos
3. Click "W" on your keyboard to start labeling the photos
4. Draw the bound box where you see the blimp or object is
5. Use keyboard shortcuts "A" to move to prevous image
6. Use keyboard shortcuts "D" to move to next image
7. Use keyboard shortcuts "Ctrl+Y" to change the output format of the label, You need to mak sure the output format is YOLO
8. You can check the output format with the toolbar on the left (CreateML, YOLO, PascalVOC) underthe "Save" button
9. Remeber to Save each photo after labeling (Ctrl+S)
10. The label files will be in the same file location as the images

## Dataset prepareation
In a object detection model training, you need to prepare three types of images (training, validation and testing). These differenet types of photos will be used in different process of the model training
 Steps to follow:
 1. Take images of the object you want to detect (it is best to have a more specific object with different orientation and lighting)
 2. Separate all the images into the three groups (train, valid,test) randomly. Ususally I use around 70% of images for train, 20% of images for valid, and 10% of images for test.
 3. Put the images and labels under the "blimp_detection" -> "dataset" according.
 For example: 
 Images for train: "blimp_detection" -> "dataset" -> "train" -> "images"
 Lbels for test: "blimp_detection" -> "dataset" -> "test" -> "labels"
 4. There is also a "data.yaml" file that allows the training script (main.py) to find the images and labels location as well as the class number and names

 ## Model training
1. Open "main.py" in Pycharm
2. The script will determine if you can use GPU with the matching packages (torch and cuda)
3. Try typing this if you have a GPU but packages do not match "pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124"
4. Paste your "data.yaml" file location with all the dataset indormation for CERN_blimp_photo_path 
5. Please use absolute path instead of a relative path 
6. you can choose the epochs and image size in model.train function
model.train(data=CERN_blimp_photo_path, epochs=100, imgsz=1080) allows you train the dataset in local storage
model.train(data="https://app.roboflow.com/ds/npaGxwz9tC?key=ja10ypscWQ", epochs=100, imgsz=640) allows you to train dataset in roboflow
model.train(data="coco8.yaml", epochs=100, imgsz=640) is for training the pretrained dataset from YOLO
7. Press "Run" if you configured all the parameters 
8. The script first prints out if you are using GPU (conda) or CPU (cpu) and scans for the images in the dataset
![alt text](Figures/image-7.png)
Figure 8: model trainig output 1 (GPU/CPU & Init)
9. This is the output when the script is scanning for dataset, sometimes some photos are corrupt, the script will try to fix. Not a big deal if you have a lot of images
![alt text](Figures/image-8.png)
Figure 8: model trainig output 1 (downloading dataset)
10. This is the output when the script starts training, it goes through all the epoch and gives you some basic training data
![alt text](Figures/image-9.png)
Figure 8: model trainig output 1 (training 1st epoch)
11. The model is finished when it trains all apoch (100 in my case)
12. It will output the results under "runs" -> "detect"
13. You can find some training graphs and the model there
14. To review the data, read the graphs

If you don't understand the graphs, you can read:
https://www.v7labs.com/blog/confusion-matrix-guide for Confusion matrix and F1-score
https://github.com/ultralytics/yolov5/issues/2180  for box loss and others

 ## Running the model prediction with webcam
1. Open "blimp_detection.py" in Pycharm under "blimp_detection"
2. Uncomment the Webcam video settings
cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set (4, 720)
3. Choose the model you want to run (Change the train file)
model = YOLO("../runs/detect/train (new_nlimp_600_100_54)/weights/best.pt") # Choose Model here

4. Press "Run"

 ## Running the model prediction with videos
1. Open "blimp_detection.py" in Pycharm under "blimp_detection"
2. Uncomment the import video settings
cap = cv2.VideoCapture("./videos/2024-08-06 12-25-53.mkv") # Chnage the name here to import another video

3. Choose the model you want to run (Change the train file)
model = YOLO("../runs/detect/train (new_nlimp_600_100_54)/weights/best.pt") # Choose Model here

4. Press "Run"

## Files explaination:
Programs:
main.py: Run on Pycharm for training a new model with dataset (output train files under run)
photos_capture.py: Run on Pycharm or VS code to take photos automatically (output photos in path location set in script)
labelImg_lanch.ippynb: python notebook used on VS code to open labelImg for image labeling

Programs under "blimp_detection":
blimp_detection: Main pretection script for object detection
blimp_detection_demo: A copy of the "blimp_detection" script when I haven't train the model which used the YOLO pretrained COCO8 model for detecting person

Folders:
blimp_detection: storing all importatant files for the blimp detection
runs -> detect: storing the output train folders from main.py
dataset: storing the labelImg package (not really the dataset for training)
YOLO_weights: storing pretrained YOLO models
Figures -> storing Readme figures

Folders under "blimp_detection":
dataset: storing the images and labels for dataset training (used in main.py)
videos: storing videos for testing