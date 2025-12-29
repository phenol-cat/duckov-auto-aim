from ultralytics import YOLO
import torch
import os

def run_training():
    # 检查环境
    if not torch.cuda.is_available():
        print("错误：CUDA 未激活，请先修复显卡驱动版本！")
        return

    # 设置模型路径
    # yolo11 nano:n small:s medium:m   目前数据集较少使用s
    model = YOLO("yolo11s.pt")

    model.train(
        data="datasets/duckov/data.yaml", 
        epochs=100,
        imgsz=640,       
        batch=16,          
        device=0,
        workers=0,
        project='runs/duckov',
        name='12-29',
        exist_ok=True
    )

if __name__ == "__main__":
    run_training()