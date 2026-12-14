import os
import torch
import numpy as np
import cv2
from datasets.crowd_fish import Crowd
from models.LDNet import vgg19
import argparse
import time

args = None


def parse_args():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--data-dir', default='C:/Users/61955/Desktop/IMBDA_ours/data/wj_300/after/test',
                        help='training data directory')
    parser.add_argument('--save-dir', default='C:/Users/61955/Desktop/IMBDA_ours/LDNet/result/0312-201428',
                        help='model directory')
    parser.add_argument('--device', default='0', help='assign device')
    parser.add_argument('--pred_points_path', type=str, default='C:/Users/61955/Desktop/IMBDA_ours/LDNet/pred_points',
                        help='save images with predicted points when pred-points-path is not empty.')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()  # set visible GPU

    # 创建保存预测点图像的文件夹
    if not os.path.exists(args.pred_points_path):
        os.makedirs(args.pred_points_path)

    model = vgg19()
    device = torch.device('cuda')
    model.to(device)
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_val.pth'), map_location=device, weights_only=True))

    datasets = Crowd(args.data_dir, 512, 8, is_gray=False, method='val')
    dataloader = torch.utils.data.DataLoader(datasets, 1, shuffle=False,
                                             num_workers=8, pin_memory=False)

    for inputs, name, imgPath in dataloader:
        inputs = inputs.to(device)
        assert inputs.size(0) == 1, 'the batch size should equal to 1'

        with torch.set_grad_enabled(False):
            outputs = model(inputs)

        vis_img = outputs[0, 0].detach().cpu().numpy()

        # 提取鱼头点位置
        density_threshold = 0.2  # 阈值设置为 0.1，可以根据需要调整
        points = np.argwhere(vis_img > density_threshold)  # 找到密度大于阈值的点

        # 加载原始图像
        original_img = cv2.imread(imgPath[0])

        # 在原始图像上绘制点
        for point in points:
            y, x = point
            # 将点坐标从密度图大小映射到原始图像大小
            original_height, original_width = original_img.shape[:2]
            density_height, density_width = vis_img.shape
            x_mapped = (x / density_width) * original_width
            y_mapped = (y / density_height) * original_height
            # 转换为整数坐标
            x_mapped = int(round(x_mapped))
            y_mapped = int(round(y_mapped))
            cv2.circle(original_img, (x_mapped, y_mapped), 3, (0, 0, 255), -1)  # 绘制红色圆点bh

        # 保存标注了预测点的原始图像
        cv2.imwrite(os.path.join(args.pred_points_path, f"{name[0]}_points.jpg"), original_img)
