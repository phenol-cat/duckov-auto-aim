import torch
import time

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"显卡型号: {torch.cuda.get_device_name(0)}")
    # 针对 4060 的简单测试
    x = torch.randn(1, 3, 640, 640).cuda()
    start = time.time()
    for _ in range(100):
        _ = x * x
    print(f"显卡热身成功，4060 状态良好！耗时: {time.time() - start:.4f}s")
else:
    print("警报：未检测到 CUDA！请检查显卡驱动或重新安装 cu118/cu121 版本的 PyTorch。")