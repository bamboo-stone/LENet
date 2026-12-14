import torch
import os
import numpy as np
import pandas as pd
from datasets.fish import Fish
from models.model import Model
import argparse
import time
import cv2

args = None

def parse_args():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--data-dir', default='/root/shared-nvme/LFNet/part_B/test',
                        help='training data directory')
    parser.add_argument('--save-dir', default='/root/shared-nvme/LFNet/Code/results/loss_ab/0712-112309')
    parser.add_argument('--device', default='0', help='assign device')
    
    parser.add_argument('--pred_density_map_path', type=str, default='/root/shared-nvme/LFNet/Code/density_map_crowd_B',
                        help='save predicted density maps when pred-density-map-path is not empty.')

    args = parser.parse_args()
    
    return args


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()

    model = Model()
    device = torch.device('cuda')
    model.to(device)
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_val.pth'), map_location=device, weights_only=True))

    model.eval()

    df = pd.DataFrame(columns=['imgNum','AverageMAE','RMSE', 'Accuracy', 'times'])
    dfIMG = pd.DataFrame(columns=['imageName', 'trueNum', 'predictNum', 'Accuracy', 'times'])
    imgIndex = 0
    start = time.time()
    totalAcc = 0
    datasets = Fish(args.data_dir, 512, 8, is_gray=False, method='test')
    dataloader = torch.utils.data.DataLoader(datasets, 1, shuffle=False,
                                             num_workers=8, pin_memory=False)
    error_minus=[]
    i = 0

    for inputs, name, imgPath in dataloader:
        startIMG = time.time()
        inputs = inputs.to(device)
        assert inputs.size(0) == 1, 'the batch size should equal to 1'

        with torch.set_grad_enabled(False):
            outputs = model(inputs)

            img_path = imgPath[0] if isinstance(imgPath[0], str) else imgPath[0][0]
            txt_path = os.path.splitext(img_path)[0] + '.txt'
            # 将 .jpg 或 .png 后缀替换为 .npy
            npy_path = os.path.splitext(img_path)[0] + '.npy'
            
            if os.path.exists(npy_path):
                gt_points = np.load(npy_path)
                GT = len(gt_points)
            else:
                print(f"Warning: {npy_path} not found, using 0 as GT")
                GT = 0
            
            pre = torch.sum(outputs).item()
            error = GT - pre
            print(name[0], error, GT, pre)
            error_minus.append(error)
            
        i += 1
        endIMG = time.time()
        acc = 1 - abs(pre - GT) / (GT + 1e-5) # 加上 1e-5 防止除以 0
        totalAcc += acc
        new = [name[0], GT, pre, acc, endIMG - startIMG]
        dfIMG.loc[imgIndex] = new
        imgIndex += 1

        est = round(pre)  # 使用 Estimated 替代 count
        vis_img = outputs[0, 0].detach().cpu().numpy()
        
        # 1. 放大密度图 (使用 INTER_CUBIC 获得更柔和的放大效果)
        new_width = 1024  
        new_height = 768  
        vis_img_resized = cv2.resize(vis_img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # 2. 高斯平滑渲染
        vis_img_resized = cv2.GaussianBlur(vis_img_resized, (31, 31), 0)
        
        # 3. 百分位数归一化
        v_min = vis_img_resized.min()
        v_max = np.percentile(vis_img_resized, 99.9)
        vis_img_resized = np.clip(vis_img_resized, v_min, v_max)
        vis_img_resized = (vis_img_resized - v_min) / (v_max - v_min + 1e-5)
        vis_img_resized = (vis_img_resized * 255).astype(np.uint8)
        
        # 4. 应用伪彩色映射 (JET 色图)
        vis_img_colored = cv2.applyColorMap(vis_img_resized, cv2.COLORMAP_JET)
        
        # ================== 新增：原图半透明叠加 ==================
        ori_img = cv2.imread(img_path)
        if ori_img is not None:
            ori_img = cv2.resize(ori_img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            # 将原图与热力图按 5:5 比例混合
            final_img = cv2.addWeighted(ori_img, 0.5, vis_img_colored, 0.5, 0)
        else:
            final_img = vis_img_colored
        # ========================================================
        
        # 5. 添加文字标注 (优化为黑边白字，防止在浅色背景看不清)
        text = f"Estimated: {est}"  
        position = (20, 60)  
        font = cv2.FONT_HERSHEY_SIMPLEX  
        font_scale = 1.5  
        thickness = 3  
        # 先画粗的黑色描边
        cv2.putText(final_img, text, position, font, font_scale, (0, 0, 0), thickness + 3)
        # 再画细的白色字体
        cv2.putText(final_img, text, position, font, font_scale, (255, 255, 255), thickness)
        
        # 6. 保存最终合成的图像
        cv2.imwrite(os.path.join(args.pred_density_map_path, str(name[0]) + '.jpg'), final_img)

    error_minus = np.array(error_minus)
    RMSE = np.sqrt(np.mean(np.square(error_minus)))
    MAE = np.mean(np.abs(error_minus))
    log_str = 'Final Test: MAE {}, RMSE {}'.format(MAE, RMSE)
    print(log_str)
    end = time.time()
    Accuracy = totalAcc / i
    new = [i, MAE, RMSE ,Accuracy, (end - start)/i]
    df.loc[0] = new
    df.to_csv(os.path.join(args.save_dir, "OriginTest.csv"), index=False)  # CSV文件路径
    dfIMG.to_csv(os.path.join(args.save_dir,"OriginTestDetial.csv"), index=False)

