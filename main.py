from ultralytics import YOLO
import torch

def run():
    torch.multiprocessing.freeze_support()
    # Load a model
    # model = YOLO("yolov8n.yaml")  # build a new model from YAML
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
    # model = YOLO("yolov8n.yaml").load("yolov8n.pt")  # build from YAML and transfer weights

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print(device)
    CERN_blimp_photo_path = "C:/Users/Kelvin Chan/CERN/object_detection_YOLO_2024/blimp_detection/dataset/data.yaml"

    # Train the model
    model.train(data=CERN_blimp_photo_path, epochs=100, imgsz=1080)
    # model.train(data="https://app.roboflow.com/ds/npaGxwz9tC?key=ja10ypscWQ", epochs=100, imgsz=640)
    # model.train(data="coco8.yaml", epochs=100, imgsz=640, )
    # torch.save(model, 'yolov8_blimp_detection.pt')
    # torch.save(model.state_dict(), 'yolov8_blimp_detection_state.pt')


if __name__ == '__main__':
    run()




