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
    parser.add_argument('--data-dir', default='/root/shared-nvme/FGCD/test',
                        help='training data directory')
    parser.add_argument('--save-dir', default='/root/shared-nvme/LFNet/Code/results/0717-100407')
    parser.add_argument('--device', default='0', help='assign device')

    args = parser.parse_args()
    
    return args


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()

    model = Model()
    device = torch.device('cuda')
    model.to(device)
    # 加上 map_location=device 防止在不同显卡配置上加载时产生额外显存占用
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
            # print(txt_path)

            with open(txt_path, encoding='utf-8') as f:
                YoloTxt = f.read().splitlines()
            GT = len(YoloTxt)
            pre = torch.sum(outputs).item()
            error = GT - pre
            print(name[0], error, GT, pre)
            error_minus.append(error)
            
        i += 1
        endIMG = time.time()
        
        # 增加对 GT 为 0 的保护，防止除零错误
        acc = 1 - abs(pre - GT) / GT if GT > 0 else (1 if pre == 0 else 0)
        totalAcc += acc
        new = [name[0], GT, pre, acc, endIMG - startIMG]
        dfIMG.loc[imgIndex] = new
        imgIndex += 1

    error_minus = np.array(error_minus)
    
    RMSE = np.sqrt(np.mean(np.square(error_minus)))
    MAE = np.mean(np.abs(error_minus))
    log_str = 'Final Test: MAE {}, RMSE {}'.format(MAE, RMSE)
    print(log_str)
    end = time.time()
    Accuracy = totalAcc / i
    new = [i, MAE, RMSE ,Accuracy, (end - start)/i]
    df.loc[0] = new
    df.to_csv(os.path.join(args.save_dir, "OriginTest_Ge.csv"), index=False)  # CSV文件路径
    dfIMG.to_csv(os.path.join(args.save_dir,"OriginTestDetial_Ge.csv"), index=False)
