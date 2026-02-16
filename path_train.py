import torch
from ultralytics import YOLO


if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    # Load a model
    model = YOLO("./path_check/yolov8n.yaml")  # load a pretrained model (recommended for training)

    print("模型加载成功！")
    model.info()  # 打印模型结构

    # 检查检测层数
    # detect = model.model.model[-1]
    # 打印核心参数验证
    # print(f"检测层数nl: {detect.nl}")  # 输出4
    # print(f"通道数ch长度: {len(detect.cv2)}")  # 输出4
    # print(f"输出维度no: {detect.no}")  # 输出69（5+16*4）
    # print(f"步长stride: {detect.stride}")  # 输出tensor([4.,8.,16.,32.])

    # 前向传播测试（获取原始张量，验证shape）
    # x = torch.randn(1, 3, 640, 640)
    # x = torch.rand(1, 3, 640, 640)  # rand生成0-1之间的数，无负数
    # model.model.eval()
    # with torch.no_grad():
        #调用底层model，获取原始张量输出
        # y_raw, preds = model.model(x)

    #检查原始输出形状
    # print(f"原始输出形状: {y_raw.shape}")

    # （可选）如果想查看高层API的Results内容
    # y_results = model(x)  # 高层API，返回Results实例
    # print("\n高层API结果验证：")
    # print(f"原始图片形状: {y_results[0].orig_shape}")  # 输出(640, 640)
    # print(f"检测框数量: {len(y_results[0].boxes)}")  # 输出0（随机输入无检测框，正常）
    # print(f"推理速度: {y_results[0].speed}")  # 输出各阶段耗时



    # Train the model with 2 GPUs
    # results = model.train(data="./path_check/path-check.yaml", device=device,optimizer='Adam',cfg="path-default.yaml")
    #
    # print(results.results_dict)