import torch
import os
import argparse
from datasets.fish import Fish
from models.model import Model

# 引入你的重参数化转换函数（请根据你的实际文件名修改）
from models.rep_model import convert_model_to_rep 

def parse_args():
    parser = argparse.ArgumentParser(description='Inference Benchmark')
    parser.add_argument('--data-dir', default='/root/shared-nvme/UF_24_GL/test')
    parser.add_argument('--save-dir', default='/root/shared-nvme/LFNet/Code/results/0713-153553')
    parser.add_argument('--device', default='0')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()
    device = torch.device('cuda')

    # 1. 加载【训练态】模型并加载权重
    print("加载训练模型权重...")
    train_model = Model().to(device)
    train_model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_val.pth'), map_location=device, weights_only=True))
    train_model.eval() # 【关键】在重参数化前，原模型必须设为 eval 模式以锁定 BN 的均值和方差

    # ================= 2. 核心：进行重参数化转换 =================
    print("正在进行模型重参数化转换，融合算子...")
    # 把多分支和 BN 拍扁，变成推理专用的单路模型
    model = convert_model_to_rep(train_model)
    model.eval() # 转换后的模型也设为 eval
    # =============================================================

    # 准备数据
    datasets = Fish(args.data_dir, 512, 8, is_gray=False, method='test')
    dataloader = torch.utils.data.DataLoader(datasets, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    # 3. 预热 (Warm-up)
    print("正在预热推理环境...")
    with torch.no_grad():
        for i, (inputs, _, _) in enumerate(dataloader):
            if i >= 50: break
            inputs = inputs.to(device, non_blocking=True)
            _ = model(inputs) # 此时运行的是融合后的极速模型
    torch.cuda.synchronize()

    # 4. 正式测量
    print("开始正式推理循环...")
    latencies = []
    
    # 使用 CUDA 事件精确计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for inputs, _, _ in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            
            start_event.record()
            _ = model(inputs)
            end_event.record()
            
            # 这里必须同步，否则只会测到记录指令的时间，而非计算时间
            torch.cuda.synchronize()
            latencies.append(start_event.elapsed_time(end_event))

    avg_ms = sum(latencies) / len(latencies)
    print(f"\n--- 最终性能指标 (重参数化后) ---")
    print(f"平均推理延迟: {avg_ms:.2f} ms")
    print(f"FPS: {1000 / avg_ms:.2f}")