使用YOLOv8对雾天车辆目标检测数据集进行训练
@[toc]

首先同学准备以下数据集，分类，搞好标签，注意以下格式。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a8bf549f9f3a4b43a1ab22b2c81c92d0.png)

雾天车辆目标检测数据集。1575张照片。划分为car一类。已经按照8:1:1划分。照片格式为png，标签格式为txt。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bef6be264ac346db82c93946a67c5562.png)使用YOLOv8对雾天车辆目标检测数据集进行训练：准备数据集、配置模型参数、训练模型、评估模型性能以及推理和结果可视化。以下是详细的指南和代码示例。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1194d67eb51e4981a517ab5482d186d3.png)

### 1. 数据集准备

同学呀，，数据集已经按照8:1:1的比例划分成训练集、验证集和测试集，并且每张图片都有对应的标签文件（格式为txt）。假设你的数据集结构如下：

```
foggy_vehicle_detection/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
data_foggy_vehicle.yaml
```

`data_foggy_vehicle.yaml` 文件内容示例：

```yaml
train: ./foggy_vehicle_detection/images/train/
val: ./foggy_vehicle_detection/images/val/
test: ./foggy_vehicle_detection/images/test/

nc: 1  # 类别数量：car
names: ['car']
```

确保每个标签文件的内容符合YOLO格式，即每行包含一个对象的类别ID、中心点x, y坐标（归一化到0-1），宽度和高度（同样归一化）。

### 2. 安装依赖库

确保安装了必要的库：

```bash
pip install ultralytics opencv-python-headless tensorboard
```

### 3. 模型训练

创建一个Python脚本来开始训练过程。这里我们以YOLOv8为例。

#### 训练脚本

```python
from ultralytics import YOLO

def main_train():
    # 加载预训练的YOLOv8n模型或从头开始定义模型
    model = YOLO('yolov8n.yaml')  # 或者直接加载预训练权重，如 'yolov8n.pt'
    
    results = model.train(
        data='./data_foggy_vehicle.yaml',
        epochs=100,  # 根据需要调整
        imgsz=640,
        batch=16,
        project='./runs/detect',
        name='foggy_vehicle_detection',
        optimizer='SGD',
        device='0',  # 使用GPU编号
        save=True,
        cache=True,
    )

if __name__ == '__main__':
    main_train()
```

### 4. 模型优化与超参数调整

根据初步训练的结果，你可能需要调整一些超参数来优化模型性能，比如学习率、batch size、epochs等。此外，可以尝试数据增强策略、使用不同的预训练权重或者微调网络架构。

### 5. 推理与结果可视化

训练完成后，我们可以利用训练好的模型对新图片进行预测，并将结果可视化。

#### 推理脚本

```python
import cv2
from PIL import Image
from ultralytics import YOLO

model = YOLO('./runs/detect/foggy_vehicle_detection/weights/best.pt')

def detect_objects(image_path):
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            label = result.names[int(box.cls)]
            confidence = box.conf
            if confidence > 0.5:  # 设置置信度阈值
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
                cv2.putText(img, f'{label} {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img

# 示例调用
result_image = detect_objects('your_test_image.png')  # 确保测试图像路径正确
Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)).show()  # 使用PIL显示图像
```

### 6. 可视化界面

为了监控训练过程，可以使用TensorBoard。在训练脚本中添加 `tensorboard=True` 参数，然后运行以下命令启动TensorBoard：

```bash
tensorboard --logdir runs/
```

然后在浏览器中访问 `http://localhost:6006` 查看训练进度和结果。

### 总结
来使用YOLOv8对雾天车辆目标检测数据集进行训练、优化、推理和结果可视化。请根据实际需求调整相关参数和代码。

可能需要根据YOLOv8的具体版本和API进行适当调整。

以上文字及代码仅供参考。
