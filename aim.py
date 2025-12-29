import dxcam
import cv2
import pydirectinput
import pyautogui
import win32api
import win32con
from ultralytics import YOLO

# ================= 配置区域 =================
model = YOLO("runs/duckov/12-29/weights/best.pt")
SCREEN_W, SCREEN_H = 2560, 1600
CROP_SIZE = 640 
HALF_CROP = CROP_SIZE // 2

# 标签索引 (请根据你的 data.yaml 确认)
ENEMY_ID = 0  # 身体/敌人全称
HEAD_ID = 1   # 头部
SELF_ID = 2   # 自己

# 瞄准参数
AIM_SPEED = 0.4
CONF_THRESHOLD = 0.626 
TRIGGER_KEY = win32con.VK_RBUTTON 

# 偏移比例 (0.1 代表向下或向上移动方框高度的 10%)
HEAD_OFFSET_DOWN = 0.15  # 头部中心往下移一点 (打脖子)
BODY_OFFSET_UP = 0.3    # 身体中心往上移一点 (打胸口)
# ===========================================

camera = dxcam.create(device_idx=0, output_color="BGR")
camera.start(target_fps=60)

print("AI 监控已启动，按住右键开始同步锁定...")

def is_trigger_pressed():
    return win32api.GetAsyncKeyState(TRIGGER_KEY) & 0x8000

try:
    while True:
        mouse_x, mouse_y = pyautogui.position()
        
        # --- 1. 始终获取图像并推理 ---
        full_frame = camera.get_latest_frame()
        if full_frame is None: continue

        x1 = max(0, mouse_x - HALF_CROP)
        y1 = max(0, mouse_y - HALF_CROP)
        x2 = min(SCREEN_W, mouse_x + HALF_CROP)
        y2 = min(SCREEN_H, mouse_y + HALF_CROP)

        crop_frame = full_frame[y1:y2, x1:x2]
        if crop_frame.size == 0: continue

        results = model.predict(crop_frame, conf=CONF_THRESHOLD, device=0, verbose=False)

        # --- 2. 目标分级筛选逻辑 ---
        heads = []
        bodies = []

        for box in results[0].boxes:
            cls = int(box.cls[0])
            # 获取归一化坐标 [中心x, 中心y, 宽, 高]
            bx, by, bw, bh = box.xywh[0].cpu().numpy()
            
            # 还原到全屏绝对坐标
            abs_x = x1 + bx
            abs_y = y1 + by

            if cls == HEAD_ID:
                # 头部逻辑：中心坐标 y 加上 高度 * 偏移量 (向下)
                offset_y = abs_y + (bh * HEAD_OFFSET_DOWN)
                heads.append((abs_x, offset_y))
            elif cls == ENEMY_ID:
                # 身体逻辑：中心坐标 y 减去 高度 * 偏移量 (向上)
                offset_y = abs_y - (bh * BODY_OFFSET_UP)
                bodies.append((abs_x, offset_y))

        # --- 3. 选择最终目标 ---
        final_target = None
        
        # 优先级：头 > 身体
        if heads:
            # 选离鼠标最近的头
            heads.sort(key=lambda t: (t[0]-mouse_x)**2 + (t[1]-mouse_y)**2)
            final_target = heads[0]
        elif bodies:
            # 没头时，选离鼠标最近的身体
            bodies.sort(key=lambda t: (t[0]-mouse_x)**2 + (t[1]-mouse_y)**2)
            final_target = bodies[0]

        # --- 4. 移动控制 (仅在按住右键时) ---
        if final_target and is_trigger_pressed():
            target_x, target_y = final_target
            dx = int((target_x - mouse_x) * AIM_SPEED)
            dy = int((target_y - mouse_y) * AIM_SPEED)

            if abs(dx) > 1 or abs(dy) > 1:
                pydirectinput.moveRel(dx, dy, relative=True)

        # 预览
        annotated_frame = results[0].plot()
        cv2.imshow("Mouse AI Scope", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    camera.stop()
    cv2.destroyAllWindows()