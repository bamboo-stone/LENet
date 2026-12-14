import os

# --- 配置路径 ---
# 包含要删除文件名的 txt 文件路径
txt_list_file = 'ignore_images.txt' 

# 你的目标文件夹路径 (也就是存放那些同名 npy, txt, jpg 文件的文件夹)
# 请务必将此处修改为实际存放数据的文件夹路径！例如：'./datasets' 或 '../data'
target_folder = '/root/shared-nvme/FGCD/test' 

# 需要删除的文件后缀列表
extensions_to_delete = ['.npy', '.txt', '.jpg']

def batch_delete_files():
    # 检查记录文件是否存在
    if not os.path.exists(txt_list_file):
        print(f"错误: 找不到文件列表 {txt_list_file}")
        return

    # 检查目标文件夹是否存在
    if not os.path.exists(target_folder):
        print(f"错误: 找不到目标文件夹 {target_folder}，请检查路径是否正确！")
        return

    # 读取 txt 文件中的基础文件名
    with open(txt_list_file, 'r', encoding='utf-8') as f:
        # 使用 strip() 去除每行末尾的换行符和空格，并过滤掉空行
        base_names = [line.strip() for line in f if line.strip()]

    deleted_count = 0
    not_found_count = 0

    print(f"开始扫描并删除，共读取到 {len(base_names)} 个文件前缀...\n")

    # 遍历每个基础文件名
    for base_name in base_names:
        # 遍历每种需要删除的后缀
        for ext in extensions_to_delete:
            # 拼接完整的文件名和绝对/相对路径
            file_name = f"{base_name}{ext}"
            file_path = os.path.join(target_folder, file_name)

            # 如果文件存在，则执行删除
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    print(f"✅ 已删除: {file_path}")
                    deleted_count += 1
                except Exception as e:
                    print(f"❌ 删除失败 {file_path}: {e}")
            else:
                # print(f"⚠️ 未找到文件: {file_path}") # 取消注释可以查看哪些文件没找到
                not_found_count += 1

    print("-" * 30)
    print(f"清理完成！")
    print(f"成功删除: {deleted_count} 个文件")
    print(f"未找到(或已删除): {not_found_count} 个文件")

if __name__ == '__main__':
    batch_delete_files()