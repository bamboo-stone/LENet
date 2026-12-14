from scipy.io import loadmat
from PIL import Image
import numpy as np
import os
from glob import glob
import cv2
import argparse
from matplotlib import pyplot as plt

def cal_new_size(im_h, im_w, min_size, max_size):
    if im_h < im_w:
        if im_h < min_size:
            ratio = 1.0 * min_size / im_h
            im_h = min_size
            im_w = round(im_w*ratio)
        elif im_h > max_size:
            ratio = 1.0 * max_size / im_h
            im_h = max_size
            im_w = round(im_w*ratio)
        else:
            ratio = 1.0
    else:
        if im_w < min_size:
            ratio = 1.0 * min_size / im_w
            im_w = min_size
            im_h = round(im_h*ratio)
        elif im_w > max_size:
            ratio = 1.0 * max_size / im_w
            im_w = max_size
            im_h = round(im_h*ratio)
        else:
            ratio = 1.0
    return im_h, im_w, ratio

def generate_data(im_path):
    img = plt.imread(im_path)
    im_h,im_w = img.shape[0],img.shape[1]
    gtData = open(im_path.replace('.jpg','.txt'), 'r',errors='ignore').readlines()
    points=[]
    for gtline in gtData:
        a = gtline.strip().split()
        if len(a) < 2:
            continue
        x = float(a[0])
        y = float(a[1])
        points.append([round(x, 6), round(y, 6)])

    points = np.array(points).astype(np.float32)
    # 过滤越界坐标
    idx_mask = (points[:, 0] >= 0) * (points[:, 0] <= im_w) * (points[:, 1] >= 0) * (points[:, 1] <= im_h)
    points = points[idx_mask]
    im_h, im_w, rr = cal_new_size(im_h, im_w, min_size, max_size)
    im = np.array(img)
    if rr != 1.0:
        im = cv2.resize(np.array(im), (im_w, im_h), cv2.INTER_CUBIC)
        points = points * rr
    return Image.fromarray(im), points

def find_dis(point):
    n = point.shape[0]
    # 0个点：外层已经拦截，这里不会走到
    if n == 1:
        # 只有1条鱼苗，无邻居，距离填充0
        return np.zeros((1, 1), dtype=np.float32)
    
    square = np.sum(point*point, axis=1)
    dis_mat = np.sqrt(np.maximum(square[:, None] - 2*np.matmul(point, point.T) + square[None, :], 0.0))

    if n >= 4:
        # 取最近3个邻居平均
        dis = np.mean(np.partition(dis_mat, 3, axis=1)[:, 1:4], axis=1, keepdims=True)
    elif n == 3:
        # 2个邻居
        dis = np.mean(np.partition(dis_mat, 2, axis=1)[:, 1:3], axis=1, keepdims=True)
    elif n == 2:
        # 1个邻居
        dis = np.mean(np.partition(dis_mat, 1, axis=1)[:, 1:2], axis=1, keepdims=True)
    return dis

def parse_args():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--origin-dir', default=r'/home/u104754241416/jupyterlab/Baseline/Code/UF_24_split',
                        help='original data directory')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    min_size = 256
    max_size = 10000

    for phase in ['train', 'val']:
        dir = os.path.join(args.origin_dir, phase)
        files = os.listdir(dir)
        img_paths = []
        for filename in files:
            portion = os.path.splitext(filename)
            if portion[1] == '.jpg':
                img_paths.append(os.path.join(dir, filename))
        
        for im_path in img_paths:
            im, points = generate_data(im_path)
            im.save(im_path)
            gd_save_path = im_path.replace('jpg', 'npy').replace('JPG', 'npy')

            if phase == 'train':
                # 核心兜底：图片无任何鱼苗（0个节点），直接存空数组，不计算距离
                if len(points) == 0:
                    np.save(gd_save_path, points)
                    continue
                dis = find_dis(points)
                points = np.concatenate((points, dis), axis=1)
            
            np.save(gd_save_path, points)