# CERN_blimp_detection

This project aims to track the position of the CERN blimp from WINDRIDER inside the ALICE cavern using webcam object detection with YOLOv8.  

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
7. I am using Python3.10 inside the vitrual environment
![alt text](image.png)


## Image Labelling
You can label your images using either Label Studio (recommended) or LabelImg.

### Installing Label Studio (recommended) -- It is more userfriendly than labelImg
To install Label Studio, follow these steps:

1. Press "WIN+R" and search cmd on WIndows and press "ok" 
2. Open the command prompt in Windows
3. Install Label Studio using pip: type "pip install label-studio" in cmd
4. Type "label-studio" to start Label Studio
5. You should see the Label Studio Browser pop up

### Installing labelImg -- You can run directly with the python notebook