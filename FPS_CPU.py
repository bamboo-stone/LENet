import torch
import os
import argparse
import time  # 引入 time 模块用于 CPU 计时
from datasets.fish import Fish
from models.model import Model

# 引入你的重参数化转换函数（请根据你的实际文件名修改）
from models.rep_model import convert_model_to_rep 

def parse_args():
    parser = argparse.ArgumentParser(description='CPU Inference Benchmark')
    parser.add_argument('--data-dir', default='/root/shared-nvme/UF_24_GL/test')
    parser.add_argument('--save-dir', default='/root/shared-nvme/LFNet/Code/results/0618-132713')
    # 移除了 --device 参数，因为纯 CPU 不需要指定 GPU 编号
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # 1. 强制设备为 CPU
    device = torch.device('cpu')
    
    # 【进阶技巧】锁定 CPU 线程数：
    # 默认情况下，PyTorch 会占用所有可用的逻辑核心，这有时会导致频繁的线程上下文切换，反而变慢。
    # 在测试时，你可以取消下一行的注释，固定线程数（比如设为你物理核心的数量）来获得更稳定的测速结果。
    # torch.set_num_threads(8) 

    # 2. 加载【训练态】模型并加载权重
    print("加载训练模型权重到 CPU...")
    train_model = Model().to(device)
    train_model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_val.pth'), map_location=device, weights_only=True))
    train_model.eval() # 【关键】在重参数化前，原模型必须设为 eval 模式以锁定 BN 的均值和方差

    # ================= 3. 核心：进行重参数化转换 =================
    print("正在进行模型重参数化转换，融合算子...")
    # 把多分支和 BN 拍扁，变成推理专用的单路模型
    model = convert_model_to_rep(train_model)
    model.eval() # 转换后的模型也设为 eval
    # =============================================================

    # 准备数据
    # 改动点：CPU 推理时，pin_memory 设为 False 即可；num_workers 可以适当调小避免与主进程抢占 CPU 资源
    datasets = Fish(args.data_dir, 512, 8, is_gray=False, method='test')
    dataloader = torch.utils.data.DataLoader(datasets, batch_size=1, shuffle=False, num_workers=4, pin_memory=False)

    # 4. 预热 (Warm-up)
    print("正在预热 CPU 推理环境...")
    # 即使在 CPU 上，由于底层 C++ 库的初始化和 CPU 缓存预热，前几次推理也会较慢
    with torch.no_grad():
        for i, (inputs, _, _) in enumerate(dataloader):
            # 改动点：CPU 预热较慢，10 到 20 次即可，50 次可能要等很久
            if i >= 15: break 
            inputs = inputs.to(device)
            _ = model(inputs) 

    # 5. 正式测量
    print("开始正式推理循环...")
    latencies = []
    
    with torch.no_grad():
        for inputs, _, _ in dataloader:
            inputs = inputs.to(device)
            
            # 改动点：CPU 计时使用 time.perf_counter()，代码是同步执行的
            start_time = time.perf_counter()
            _ = model(inputs)
            end_time = time.perf_counter()
            
            # 转换为毫秒
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)

    avg_ms = sum(latencies) / len(latencies)
    print(f"\n--- 最终性能指标 (纯 CPU 重参数化后) ---")
    print(f"测试样本数: {len(latencies)}")
    print(f"平均推理延迟: {avg_ms:.2f} ms")
    print(f"FPS: {1000 / avg_ms:.2f}")