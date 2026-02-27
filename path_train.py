import torch
from ultralytics import YOLO


if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Train the model with 2 GPUs
    results = model.train(data="./path_check/path-check.yaml", device=device,optimizer='Adam',cfg="path-default.yaml")

    print(results.results_dict)
    print("modle")