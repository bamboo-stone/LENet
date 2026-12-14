import os
import shutil
import numpy as np
import pandas as pd


CSV_PATH = r'/home/u104754241416/jupyterlab/Baseline/Code/鱼苗数量统计.csv'
DATASET_DIR = r'/home/u104754241416/jupyterlab/Baseline/Code/UF_24'
OUTPUT_DIR = r'/home/u104754241416/jupyterlab/Baseline/Code/UF_24_split'
RANDOM_SEED = 42


df = pd.read_csv(CSV_PATH)
print("CSV所有列名：", df.columns.tolist())
assert "图片文件名" in df.columns, "CSV缺少【图片文件名】列"
assert "鱼苗数量" in df.columns, "CSV缺少【鱼苗数量】列"

# 分层分箱依据鱼苗数量
BINS = [0, 20, 40, 60, 80, 100, 150]
df["density_level"] = pd.cut(
    df["鱼苗数量"],
    bins=BINS,
    labels=False,
    include_lowest=True
)

# 总样本划分比例
N = len(df)
TARGET_TRAIN = int(round(N * 0.7))
TARGET_VAL = int(round(N * 0.1))
TARGET_TEST = N - TARGET_TRAIN - TARGET_VAL

print(f"Total : {N}")
print(f"Train : {TARGET_TRAIN}")
print(f"Val   : {TARGET_VAL}")
print(f"Test  : {TARGET_TEST}")

# 分层随机划分，修复只读数组报错
rng = np.random.RandomState(RANDOM_SEED)
train_list = []
val_list = []
test_list = []

for level in sorted(df["density_level"].unique()):
    subset = df[df["density_level"] == level]
    idx = subset.index.to_numpy().copy()
    rng.shuffle(idx)
    n = len(idx)

    n_train = round(n * 0.7)
    n_val = round(n * 0.1)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train+n_val]
    test_idx = idx[n_train+n_val:]

    train_list.append(df.loc[train_idx])
    val_list.append(df.loc[val_idx])
    test_list.append(df.loc[test_idx])

train_df = pd.concat(train_list).reset_index(drop=True)
val_df = pd.concat(val_list).reset_index(drop=True)
test_df = pd.concat(test_list).reset_index(drop=True)

# 微调样本数量严格7:1:2
def move_one(src, dst):
    sample = src.sample(n=1, random_state=RANDOM_SEED)
    src = src.drop(sample.index)
    dst = pd.concat([dst, sample], ignore_index=True)
    return src, dst

while len(train_df) < TARGET_TRAIN:
    val_df, train_df = move_one(val_df, train_df)
while len(train_df) > TARGET_TRAIN:
    train_df, val_df = move_one(train_df, val_df)
while len(val_df) < TARGET_VAL:
    test_df, val_df = move_one(test_df, val_df)
while len(val_df) > TARGET_VAL:
    val_df, test_df = move_one(val_df, test_df)

assert len(train_df) == TARGET_TRAIN
assert len(val_df) == TARGET_VAL
assert len(test_df) == TARGET_TEST

# 创建输出文件夹
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

# 修复复制逻辑：文件名自带.jpg，不再补零、不再重复加后缀
def copy_files(df_split, split_name):
    save_dir = os.path.join(OUTPUT_DIR, split_name)
    missing_jpg = 0
    missing_txt = 0
    total = len(df_split)
    print(f"\n开始复制 {split_name} 集，共{total}张")
    
    for full_name in df_split["图片文件名"]:
        # 文件名直接用csv里原始值（如810.jpg），不再zfill和拼接.jpg
        base_name = full_name.replace(".jpg", "")
        jpg_src = os.path.join(DATASET_DIR, full_name)
        txt_src = os.path.join(DATASET_DIR, f"{base_name}.txt")
        
        jpg_dst = os.path.join(save_dir, full_name)
        txt_dst = os.path.join(save_dir, f"{base_name}.txt")

        if os.path.exists(jpg_src):
            shutil.copy2(jpg_src, jpg_dst)
        else:
            missing_jpg += 1
            print(f"缺失图片：{jpg_src}")

        if os.path.exists(txt_src):
            shutil.copy2(txt_src, txt_dst)
        else:
            missing_txt += 1
            print(f"缺失标注txt：{txt_src}")
    
    print(f"{split_name} 复制完成 | 缺失jpg:{missing_jpg} 缺失txt:{missing_txt}")

copy_files(train_df, "train")
copy_files(val_df, "val")
copy_files(test_df, "test")

# 导出CSV：同时保存【图片文件名】+【鱼苗数量】两列
train_df[["图片文件名", "鱼苗数量"]].to_csv(
    os.path.join(OUTPUT_DIR, "train.csv"),
    index=False
)
val_df[["图片文件名", "鱼苗数量"]].to_csv(
    os.path.join(OUTPUT_DIR, "val.csv"),
    index=False
)
test_df[["图片文件名", "鱼苗数量"]].to_csv(
    os.path.join(OUTPUT_DIR, "test.csv"),
    index=False
)

print("\n数据集划分全部完成！")
print("Train样本数:", len(train_df))
print("Val样本数  :", len(val_df))
print("Test样本数 :", len(test_df))