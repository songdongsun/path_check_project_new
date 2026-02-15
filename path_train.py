import torch
from ultralytics import YOLO


if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    # Load a model
    model = YOLO("./path_check/yolov8n.yaml")  # load a pretrained model (recommended for training)

    print("模型加载成功！")
    model.info()  # 打印模型结构

    # Train the model with 2 GPUs
    results = model.train(data="./path_check/path-check.yaml", device=device,optimizer='Adam',cfg="path-default.yaml")

    print(results.results_dict)