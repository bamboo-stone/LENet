import torch
import os
import argparse
from datasets.fish import Fish
from models.model import Model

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

    model = Model().to(device)

    model.eval()

    datasets = Fish(args.data_dir, 512, 8, is_gray=False, method='test')
    dataloader = torch.utils.data.DataLoader(datasets, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    print("正在预热推理环境...")
    with torch.no_grad():
        for i, (inputs, _, _) in enumerate(dataloader):
            if i >= 50: break
            inputs = inputs.to(device, non_blocking=True)
            _ = model(inputs) # 此时运行的是融合后的极速模型
    torch.cuda.synchronize()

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
    