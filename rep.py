import torch
import os
import numpy as np
import pandas as pd
from datasets.fish import Fish
from models.model import Model
import argparse
import time
import cv2

from models.rep_model import convert_model_to_rep 

args = None

def parse_args():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--data-dir', default='/root/shared-nvme/LFNet/data/test',
                        help='training data directory')
    parser.add_argument('--save-dir', default='/root/shared-nvme/LFNet/Code/results/0618-132713')
    parser.add_argument('--device', default='0', help='assign device')

    args = parser.parse_args()
    
    return args

if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()
    device = torch.device('cuda')

    print("加载训练模型权重...")
    train_model = Model().to(device)
    train_model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_val.pth'), map_location=device, weights_only=True))
    train_model.eval()

    print("正在进行模型重参数化转换，融合算子...")
    model = convert_model_to_rep(train_model)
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
        acc = 1 - abs(pre - GT) / GT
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
    df.to_csv(os.path.join(args.save_dir, "OriginTest_rep.csv"), index=False)  # CSV文件路径
    dfIMG.to_csv(os.path.join(args.save_dir,"OriginTestDetial_rep.csv"), index=False)
