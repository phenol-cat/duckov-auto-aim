import cv2
import os


def extract_frames_for_duckov(video_path, output_folder, frame_interval=20):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)

    # 获取视频原始分辨率，确保抽帧不失真
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频分辨率: {width}x{height}")

    count = 0
    saved_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if count % frame_interval == 0:
            # 塔科夫/鸭科夫这类游戏光影重要，保持高质量保存
            save_path = os.path.join(output_folder, f"{video_name}_{saved_count:04d}.jpg")
            cv2.imwrite(save_path, frame)
            saved_count += 1
        count += 1

    cap.release()
    print(f"抽帧完成，共生成 {saved_count} 张图片。")


if __name__ == "__main__":
    # 自动处理 videos 文件夹下的所有视频
    video_dir = "videos"
    output_dir = "raw_images"
    if not os.path.exists(video_dir):
        os.makedirs(video_dir)
        print(f"请将游戏视频放入 {video_dir} 文件夹后再运行。")
    else:
        for file in os.listdir(video_dir):
            if file.endswith(('.mp4', '.mov', '.avi')):
                extract_frames_for_duckov(os.path.join(video_dir, file), output_dir)