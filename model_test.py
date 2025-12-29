from ultralytics import YOLO
import os
import cv2

def run_static_test():
    # 1. 加载训练好的权重文件
    # 请确保路径指向你最新的 best.pt
    model_path = "runs/duckov/fix_path_exp/weights/best.pt" 
    if not os.path.exists(model_path):
        print(f"错误：找不到权重文件 {model_path}，请检查路径！")
        return

    model = YOLO(model_path)

    # 2. 设置输入和输出路径
    # 使用你存放未标记图片的 rawImage 文件夹
    source_dir = "raw_images" 
    output_dir = "test_results"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 3. 执行推理
    # conf=0.4: 只有模型认为把握大于 40% 的目标才会显示
    # imgsz=1280: 针对你 2K 屏幕的分辨率，提高检测尺寸以防漏掉小的鸭子头
    print(f"正在测试 {source_dir} 中的图片...")
    results = model.predict(
        source=source_dir,
        conf=0.4,           
        imgsz=1280,         
        save=True,          # 自动保存画框后的图片
        project=output_dir, # 保存到这个大文件夹
        name="run_1",       # 每次测试的小子文件夹名
        device=0            # 使用 4060 显卡加速
    )

    print(f"\n测试完成！")
    print(f"结果已保存在: {output_dir}/run_1")

if __name__ == "__main__":
    run_static_test()