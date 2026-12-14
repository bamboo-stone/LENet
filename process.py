import os
import csv

def count_txt_coords(folder_path, csv_save_path):
    # 支持的图片后缀
    img_suffix = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG")
    record_list = []

    # 遍历文件夹所有文件
    for file_name in os.listdir(folder_path):
        full_file_path = os.path.join(folder_path, file_name)
        # 跳过子文件夹，只处理文件
        if os.path.isdir(full_file_path):
            continue

        # 判断是否为图片
        if file_name.endswith(img_suffix):
            # 获取不带后缀的基础文件名
            base_name = os.path.splitext(file_name)[0]
            # 对应txt文件路径
            txt_path = os.path.join(folder_path, f"{base_name}.txt")

            fish_count = 0
            # 如果txt存在，统计非空行数=鱼苗数量
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    for line in f:
                        strip_line = line.strip()
                        if strip_line:
                            fish_count += 1
            
            record_list.append([file_name, fish_count])
    
    # 写入csv文件
    with open(csv_save_path, "w", encoding="utf-8-sig", newline="") as csv_f:
        writer = csv.writer(csv_f)
        # 修改表头
        writer.writerow(["图片文件名", "鱼苗数量"])
        writer.writerows(record_list)
    
    print(f"处理完成！CSV记录已保存至：{csv_save_path}")
    print(f"总计处理图片数量：{len(record_list)}")

if __name__ == "__main__":
    # 图片文件夹路径
    target_folder = r"/home/u104754241416/jupyterlab/Baseline/Code/UF_24"
    # 自定义CSV完整保存路径
    csv_output_path = r"/home/u104754241416/jupyterlab/Baseline/Code/鱼苗数量统计.csv"

    count_txt_coords(target_folder, csv_output_path)
