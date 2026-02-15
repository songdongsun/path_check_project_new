import os
import xml.etree.ElementTree as ET
from PIL import Image
from tqdm import tqdm  # 可选，用于显示进度条

# ===================== 配置参数（根据你的数据集修改） =====================
# VOC XML 文件所在文件夹
VOC_ANNOTATIONS_DIR = r"E:\work_space\path_check_project\path_check\data\China_MotorBike\train\annotations\xmls"
# YOLO TXT 文件保存文件夹（会自动创建）
YOLO_LABELS_DIR = r"/path_check/data/datayolo/labels"
# 图片所在文件夹（用于读取图片尺寸，必须与XML标注对应）
IMAGES_DIR = r"E:\work_space\path_check_project\path_check\data\China_MotorBike\train\images"
# 类别映射：key是VOC XML中的类别名，value是YOLO的类别ID（从0开始）
# 请根据你的数据集类别修改！！！
CLASS_MAPPING = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3,
    "Repair":4
}


# ===================== 核心转换函数 =====================
def voc_to_yolo(xml_file_path):
    """
    将单个VOC XML文件转换为YOLO TXT文件
    :param xml_file_path: VOC XML文件的路径
    """
    # 1. 解析XML文件
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    # 2. 获取图片文件名和尺寸
    img_filename = root.find("filename").text
    img_path = os.path.join(IMAGES_DIR, img_filename)

    # 检查图片是否存在
    if not os.path.exists(img_path):
        print(f"警告：图片 {img_path} 不存在，跳过该标注文件")
        return

    # 读取图片宽高（优先从图片读取，避免XML中尺寸错误）
    with Image.open(img_path) as img:
        img_width, img_height = img.size

    # 3. 遍历所有标注的目标
    yolo_lines = []
    for obj in root.iter("object"):
        # 获取类别名
        class_name = obj.find("name").text.strip()
        # 跳过不在类别映射中的目标
        if class_name not in CLASS_MAPPING:
            print(f"警告：类别 {class_name} 未在CLASS_MAPPING中定义，跳过该目标")
            continue
        class_id = CLASS_MAPPING[class_name]

        # 获取VOC边界框坐标
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # 4. 转换为YOLO格式（归一化中心坐标、宽高）
        # 计算中心坐标
        center_x = (xmin + xmax) / 2.0 / img_width
        center_y = (ymin + ymax) / 2.0 / img_height
        # 计算宽高
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        # 确保坐标在0-1范围内（防止标注越界）
        center_x = max(0.0, min(1.0, center_x))
        center_y = max(0.0, min(1.0, center_y))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        # 拼接YOLO格式的行（保留6位小数，保证精度）
        yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

    # 5. 写入YOLO TXT文件
    # 创建YOLO标签文件夹（如果不存在）
    os.makedirs(YOLO_LABELS_DIR, exist_ok=True)
    # TXT文件名与XML文件名一致（替换后缀）
    txt_filename = os.path.splitext(os.path.basename(xml_file_path))[0] + ".txt"
    txt_file_path = os.path.join(YOLO_LABELS_DIR, txt_filename)

    with open(txt_file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))


# ===================== 批量处理函数 =====================
def batch_convert():
    """批量转换文件夹下所有VOC XML文件"""
    # 获取所有XML文件
    xml_files = [f for f in os.listdir(VOC_ANNOTATIONS_DIR) if f.endswith(".xml")]
    if not xml_files:
        print(f"错误：在 {VOC_ANNOTATIONS_DIR} 中未找到任何XML文件")
        return

    # 批量转换（显示进度条）
    print(f"开始转换 {len(xml_files)} 个标注文件...")
    for xml_file in tqdm(xml_files):
        xml_file_path = os.path.join(VOC_ANNOTATIONS_DIR, xml_file)
        voc_to_yolo(xml_file_path)

    print(f"转换完成！YOLO标签文件已保存至：{YOLO_LABELS_DIR}")


# ===================== 执行转换 =====================
if __name__ == "__main__":
    # 可选：安装tqdm（如果需要进度条）
    # pip install tqdm
    batch_convert()