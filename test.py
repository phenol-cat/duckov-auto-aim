import cv2
import os
import random
import shutil

# ================= 配置 =================
# 原始大图和标签的路径 (改为你的真实路径)
SOURCE_IMAGES = r"D:\Toolbox\PycharmProjects\learn_torch\datasets\duckov\train\images"
SOURCE_LABELS = r"D:\Toolbox\PycharmProjects\learn_torch\datasets\duckov\train\labels"

# 新数据集输出路径
OUTPUT_BASE = r"D:\Toolbox\PycharmProjects\learn_torch\datasets\duckov_crop"
OUTPUT_IMAGES = os.path.join(OUTPUT_BASE, "train", "images")
OUTPUT_LABELS = os.path.join(OUTPUT_BASE, "train", "labels")

# 切片参数
CROP_SIZE = 640  # 切片大小 (与推理时的视窗一致)
CROPS_PER_TARGET = 3 # 每个目标生成几张切片 (数据增强)
# =======================================

def convert_yolo_to_pixel(yolo_line, img_w, img_h):
    # 将归一化坐标转为绝对像素坐标
    c, x, y, w, h = map(float, yolo_line.split())
    x1 = int((x - w / 2) * img_w)
    y1 = int((y - h / 2) * img_h)
    x2 = int((x + w / 2) * img_w)
    y2 = int((y + h / 2) * img_h)
    return int(c), x1, y1, x2, y2

def convert_pixel_to_yolo(x1, y1, x2, y2, crop_w, crop_h):
    # 将切片内的绝对坐标转回 YOLO 归一化坐标
    # 还要处理被切断的物体 (限制在 0-crop_size 之间)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(crop_w, x2); y2 = min(crop_h, y2)
    
    if x2 <= x1 or y2 <= y1: return None # 物体完全在切片外

    box_w = x2 - x1
    box_h = y2 - y1
    x_c = x1 + box_w / 2
    y_c = y1 + box_h / 2
    
    return f"{x_c/crop_w:.6f} {y_c/crop_h:.6f} {box_w/crop_w:.6f} {box_h/crop_h:.6f}"

def generate_crops():
    # 1. 清理并重建输出目录
    if os.path.exists(OUTPUT_BASE): shutil.rmtree(OUTPUT_BASE)
    os.makedirs(OUTPUT_IMAGES)
    os.makedirs(OUTPUT_LABELS)

    # 2. 遍历所有原始图片
    img_files = [f for f in os.listdir(SOURCE_IMAGES) if f.endswith(('.jpg', '.png'))]
    print(f"找到 {len(img_files)} 张原始大图，开始切片...")

    total_crops = 0
    
    for img_file in img_files:
        label_file = os.path.splitext(img_file)[0] + ".txt"
        src_img_path = os.path.join(SOURCE_IMAGES, img_file)
        src_label_path = os.path.join(SOURCE_LABELS, label_file)

        if not os.path.exists(src_label_path): continue

        # 读取图片
        img = cv2.imread(src_img_path)
        if img is None: continue
        img_h, img_w = img.shape[:2]

        # 读取所有目标
        targets = []
        with open(src_label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                targets.append(convert_yolo_to_pixel(line, img_w, img_h))

        # === 核心逻辑：围绕每个目标生成切片 ===
        for i, (cls_id, tx1, ty1, tx2, ty2) in enumerate(targets):
            # 目标中心点
            t_cx, t_cy = (tx1 + tx2) // 2, (ty1 + ty2) // 2

            for j in range(CROPS_PER_TARGET):
                # 随机抖动中心点 (模拟鼠标在目标附近晃动)
                # 偏移范围控制在 +- 150 像素内，确保目标还在视野里
                offset_x = random.randint(-150, 150)
                offset_y = random.randint(-150, 150)
                
                # 计算切片左上角 (crop_x, crop_y)
                crop_x = max(0, min(img_w - CROP_SIZE, t_cx + offset_x - CROP_SIZE // 2))
                crop_y = max(0, min(img_h - CROP_SIZE, t_cy + offset_y - CROP_SIZE // 2))

                # 执行切片
                crop_img = img[crop_y:crop_y+CROP_SIZE, crop_x:crop_x+CROP_SIZE]

                # === 计算新标签 ===
                new_labels = []
                for (t_c, t_x1, t_y1, t_x2, t_y2) in targets:
                    # 将大图坐标转换为相对于切片的坐标
                    # new_x = old_x - crop_x
                    res = convert_pixel_to_yolo(t_x1 - crop_x, t_y1 - crop_y, 
                                              t_x2 - crop_x, t_y2 - crop_y, 
                                              CROP_SIZE, CROP_SIZE)
                    if res:
                        new_labels.append(f"{t_c} {res}")

                # 只有切片里包含物体时才保存
                if new_labels:
                    save_name = f"{os.path.splitext(img_file)[0]}_crop_{i}_{j}"
                    cv2.imwrite(os.path.join(OUTPUT_IMAGES, save_name + ".jpg"), crop_img)
                    with open(os.path.join(OUTPUT_LABELS, save_name + ".txt"), 'w') as lf:
                        lf.write("\n".join(new_labels))
                    total_crops += 1

    # 复制几张 val 文件夹用于验证 (这里简单起见，不切分验证集了，直接用切好的做验证也可以)
    shutil.copytree(os.path.join(OUTPUT_BASE, "train"), os.path.join(OUTPUT_BASE, "val"))
    
    print(f"✅ 处理完成！生成了 {total_crops} 张模拟视角的切片数据。")
    print(f"新数据集位置: {OUTPUT_BASE}")

if __name__ == "__main__":
    generate_crops()