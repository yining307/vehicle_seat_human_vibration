"""
ISO 2631-1 频率加权与舒适性评价模块

功能：
1. 实现Wk频率加权滤波器（用于垂向整车振动）
2. 计算舒适性指标：a_w,rms 和 VDV

原理简介：
- 人体对不同频率振动的敏感度不同
- ISO 2631规定了多条加权曲线（Wk用于垂向坐姿）
- 把原始加速度通过滤波器，得到"人感觉到的加速度"
- 加权均方根值越大，舒适性越差
"""

import numpy as np
from scipy import signal


def iso2631_wk_filter(acc, fs):
    """
    ISO 2631-1 Wk频率加权滤波器
    
    用途：对垂向加速度进行频率加权（适用于坐姿整车振动）
    
    参数：
        acc: 原始加速度时间历程 [m/s²]，一维numpy数组
        fs: 采样频率 [Hz]
        
    返回：
        acc_weighted: 加权后的加速度 [m/s²]
        
    参数来源：
        ISO 2631-1:1997标准，以及GitHub开源实现
        janiex/SimulinkMatlab (ISO2631.m)
    """
    # === Wk加权参数（来自ISO 2631-1标准） ===
    f1 = 0.4     # 带通下限频率 [Hz]
    f2 = 100.0   # 带通上限频率 [Hz]
    f3 = f4 = 12.5  # 加速度-速度转换频率 [Hz]
    q4 = 0.63    # 品质因数
    f5 = 2.37    # 上升阶梯频率1 [Hz]
    q5 = 0.91
    f6 = 3.35    # 上升阶梯频率2 [Hz]
    q6 = 0.91
    
    # 转换为角频率
    w1 = 2 * np.pi * f1
    w2 = 2 * np.pi * f2
    w3 = 2 * np.pi * f3
    w4 = 2 * np.pi * f4
    w5 = 2 * np.pi * f5
    w6 = 2 * np.pi * f6
    
    # === 步骤1：带通滤波 (0.4 - 100 Hz) ===
    a = 1.0 / (w2**2)
    e = w1**2
    
    # 高通部分传递函数系数
    numfh = [1.0, 0.0, 0.0]
    denfh = [1.0, np.sqrt(2.0) * w1, e]
    
    # 低通部分传递函数系数
    numfl = [0.0, 0.0, 1.0]
    denfl = [a, np.sqrt(2.0) / w2, 1.0]
    
    # 带通 = 高通 * 低通（卷积）
    numf = np.convolve(numfh, numfl)
    denf = np.convolve(denfh, denfl)
    
    # 用双线性变换将连续时间系统转换为离散时间系统
    numdf, dendf = signal.bilinear(numf, denf, fs)
    
    # 滤波
    y = signal.lfilter(numdf, dendf, acc)
    
    # === 步骤2：Wk权重滤波 ===
    # 加速度-速度过渡滤波器
    numav = [1.0 / w3, 1.0]
    denav = [1.0 / (w4**2), 1.0 / (q4 * w4), 1.0]
    
    # 上升阶梯滤波器
    numus = np.array([1.0 / (w5**2), 1.0 / (q5 * w5), 1.0]) * ((w5 / w6) ** 2)
    denus = [1.0 / (w6**2), 1.0 / (q6 * w6), 1.0]
    
    # 权重传递函数 = 加速度-速度 * 上升阶梯
    numw = np.convolve(numav, numus)
    denw = np.convolve(denav, denus)
    
    # 离散化
    numdw, dendw = signal.bilinear(numw, denw, fs)
    
    # 最终加权滤波
    acc_weighted = signal.lfilter(numdw, dendw, y)
    
    return acc_weighted


def calculate_comfort_metrics(acc_weighted, fs, duration=None):
    """
    计算舒适性指标
    
    参数：
        acc_weighted: 加权后的加速度 [m/s²]
        fs: 采样频率 [Hz]
        duration: 评估时长 [s]（如果为None则使用全部数据）
        
    返回：
        metrics: 字典，包含：
            - 'a_w_rms': 加权均方根加速度 [m/s²]
            - 'VDV': 振动剂量值 [m/s^1.75]
            - 'crest_factor': 峰值因子
    """
    if duration is not None:
        # 只取指定时长的数据
        n_samples = int(duration * fs)
        acc_weighted = acc_weighted[:n_samples]
    
    # 去除初始瞬态（前1秒）
    transient_samples = int(1.0 * fs)
    if len(acc_weighted) > transient_samples:
        acc_weighted = acc_weighted[transient_samples:]
    
    # 加权均方根加速度（主要指标）
    # a_w,rms = sqrt(mean(a_w^2))
    a_w_rms = np.sqrt(np.mean(acc_weighted**2))
    
    # 振动剂量值VDV（对冲击更敏感）
    # VDV = (∫ a_w(t)^4 dt)^(1/4)
    dt = 1.0 / fs
    vdv = (np.trapz(acc_weighted**4, dx=dt)) ** 0.25
    
    # 峰值因子（衡量冲击性）
    # CF = max(|a_w|) / a_w,rms
    crest_factor = np.max(np.abs(acc_weighted)) / a_w_rms if a_w_rms > 0 else 0
    
    metrics = {
        'a_w_rms': a_w_rms,
        'VDV': vdv,
        'crest_factor': crest_factor
    }
    
    return metrics


def evaluate_comfort(acc_pelvis, fs):
    """
    完整的舒适性评价流程（一站式函数）
    
    参数：
        acc_pelvis: 骨盆原始加速度 [m/s²]
        fs: 采样频率 [Hz]
        
    返回：
        acc_weighted: 加权加速度
        metrics: 舒适性指标字典
    """
    # 步骤1：Wk加权滤波
    acc_weighted = iso2631_wk_filter(acc_pelvis, fs)
    
    # 步骤2：计算舒适性指标
    metrics = calculate_comfort_metrics(acc_weighted, fs)
    
    return acc_weighted, metrics


def comfort_level_description(a_w_rms):
    """
    根据a_w,rms值给出舒适性等级描述
    
    参考标准：ISO 2631-1 附录
    
    参数：
        a_w_rms: 加权均方根加速度 [m/s²]
        
    返回：
        level: 舒适性等级描述字符串
    """
    if a_w_rms < 0.315:
        return "不舒适 (Not uncomfortable)"
    elif a_w_rms < 0.63:
        return "有些不舒适 (A little uncomfortable)"
    elif a_w_rms < 1.0:
        return "相当不舒适 (Fairly uncomfortable)"
    elif a_w_rms < 1.6:
        return "不舒适 (Uncomfortable)"
    elif a_w_rms < 2.5:
        return "很不舒适 (Very uncomfortable)"
    else:
        return "极其不舒适 (Extremely uncomfortable)"


# 快速测试代码
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    # 生成测试信号：混合不同频率的正弦波
    fs = 500  # 采样频率
    t = np.linspace(0, 10, fs * 10)
    
    # 模拟振动：1Hz + 5Hz + 10Hz
    acc_test = (
        0.5 * np.sin(2 * np.pi * 1 * t) +
        0.3 * np.sin(2 * np.pi * 5 * t) +
        0.2 * np.sin(2 * np.pi * 10 * t)
    )
    
    # Wk加权
    acc_weighted = iso2631_wk_filter(acc_test, fs)
    
    # 计算指标
    metrics = calculate_comfort_metrics(acc_weighted, fs)
    
    # 绘图对比
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    
    axes[0].plot(t, acc_test, label='原始加速度')
    axes[0].set_ylabel('加速度 [m/s²]')
    axes[0].set_title('ISO 2631-1 Wk加权前后对比')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(t, acc_weighted, label='加权加速度', color='orange')
    axes[1].set_xlabel('时间 [s]')
    axes[1].set_ylabel('加速度 [m/s²]')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 输出结果
    print('=== 舒适性评价结果 ===')
    print(f'加权均方根加速度 a_w,rms: {metrics["a_w_rms"]:.4f} m/s²')
    print(f'振动剂量值 VDV: {metrics["VDV"]:.4f} m/s^1.75')
    print(f'峰值因子: {metrics["crest_factor"]:.2f}')
    print(f'舒适性等级: {comfort_level_description(metrics["a_w_rms"])}')
