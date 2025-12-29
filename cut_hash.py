import os

# 修改为你 labels 文件夹的真实路径
label_path = r'D:\Toolbox\PycharmProjects\learn_torch\datasets\duckov\val\labels'

files = os.listdir(label_path)
count = 0

for filename in files:
    if filename.endswith(".txt") and "-" in filename:
        # 寻找第一个连字符 '-' 并取其后的部分
        new_name = filename.split("-", 1)[1] 
        
        old_file = os.path.join(label_path, filename)
        new_file = os.path.join(label_path, new_name)
        
        # 执行重命名
        try:
            os.rename(old_file, new_file)
            count += 1
        except FileExistsError:
            print(f"跳过: {new_name} 已存在")

print(f"成功重命名 {count} 个标签文件！")