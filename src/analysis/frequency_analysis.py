"""
频域分析模块

功能：
1. 计算加速度信号的功率谱密度（PSD）
2. 统计特定频段内的能量分布
3. 识别主共振频率

用途：
- 分析骨盆加速度在人体敏感频段（2-6 Hz, 8-12 Hz）内的能量
- 验证悬架/座椅隔振效果
"""

import numpy as np
from scipy import signal


def compute_psd(acceleration, fs, method='welch', nperseg=None):
    """
    计算加速度信号的功率谱密度（PSD）
    
    参数：
        acceleration: 加速度时间历程 [m/s²]
        fs: 采样频率 [Hz]
        method: PSD估计方法，'welch'（推荐）或'periodogram'
        nperseg: Welch方法的分段长度，默认为fs*2（即2秒窗口）
        
    返回：
        freq: 频率数组 [Hz]
        psd: 功率谱密度 [(m/s²)²/Hz]
    """
    if nperseg is None:
        nperseg = min(int(fs * 2), len(acceleration) // 4)
    
    if method == 'welch':
        freq, psd = signal.welch(
            acceleration,
            fs=fs,
            window='hann',
            nperseg=nperseg,
            noverlap=nperseg // 2,
            scaling='density'
        )
    elif method == 'periodogram':
        freq, psd = signal.periodogram(
            acceleration,
            fs=fs,
            window='hann',
            scaling='density'
        )
    else:
        raise ValueError(f"不支持的方法: {method}")
    
    return freq, psd


def compute_band_energy(freq, psd, freq_range):
    """
    计算指定频段内的能量
    
    参数：
        freq: 频率数组 [Hz]
        psd: 功率谱密度 [(m/s²)²/Hz]
        freq_range: 频率范围 (f_min, f_max) [Hz]
        
    返回：
        energy: 频段内能量（积分PSD） [(m/s²)²]
        rms: 频段内RMS加速度 [m/s²]
    """
    f_min, f_max = freq_range
    mask = (freq >= f_min) & (freq <= f_max)
    
    if not np.any(mask):
        return 0.0, 0.0
    
    # 用梯形积分计算能量
    energy = np.trapz(psd[mask], freq[mask])
    rms = np.sqrt(energy)
    
    return energy, rms


def find_dominant_frequency(freq, psd, freq_range=None):
    """
    找到主导频率（PSD峰值对应的频率）
    
    参数：
        freq: 频率数组 [Hz]
        psd: 功率谱密度 [(m/s²)²/Hz]
        freq_range: 可选的频率搜索范围 (f_min, f_max)
        
    返回：
        f_peak: 主导频率 [Hz]
        psd_peak: 对应的PSD值 [(m/s²)²/Hz]
    """
    if freq_range is not None:
        f_min, f_max = freq_range
        mask = (freq >= f_min) & (freq <= f_max)
        freq_search = freq[mask]
        psd_search = psd[mask]
    else:
        freq_search = freq
        psd_search = psd
    
    if len(psd_search) == 0:
        return 0.0, 0.0
    
    idx_peak = np.argmax(psd_search)
    f_peak = freq_search[idx_peak]
    psd_peak = psd_search[idx_peak]
    
    return f_peak, psd_peak


def analyze_human_sensitive_bands(freq, psd):
    """
    分析人体敏感频段的能量分布
    
    人体对垂向振动的敏感频段：
    - 2-6 Hz: 第一敏感区（内脏、脊椎共振）
    - 8-12 Hz: 第二敏感区
    - 3-5 Hz: 座椅软垫难以隔振的关键频段
    
    参数：
        freq: 频率数组 [Hz]
        psd: 功率谱密度 [(m/s²)²/Hz]
        
    返回：
        result: 字典，包含各频段的能量、RMS、主频
    """
    # 定义人体敏感频段
    bands = {
        '2-6_Hz': (2.0, 6.0),
        '3-5_Hz': (3.0, 5.0),
        '8-12_Hz': (8.0, 12.0),
        '0-20_Hz': (0.0, 20.0)  # 全频段（人体感知范围）
    }
    
    result = {}
    for band_name, freq_range in bands.items():
        energy, rms = compute_band_energy(freq, psd, freq_range)
        f_peak, psd_peak = find_dominant_frequency(freq, psd, freq_range)
        
        result[band_name] = {
            'freq_range': freq_range,
            'energy': energy,
            'rms': rms,
            'dominant_freq': f_peak,
            'peak_psd': psd_peak
        }
    
    return result


# 快速测试
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    # 生成测试信号：混合多个频率
    fs = 500
    t = np.linspace(0, 10, fs * 10)
    acc_test = (
        0.5 * np.sin(2 * np.pi * 4 * t) +   # 4 Hz（人体敏感区）
        0.3 * np.sin(2 * np.pi * 10 * t) +  # 10 Hz（第二敏感区）
        0.1 * np.sin(2 * np.pi * 15 * t)    # 15 Hz
    )
    
    # 计算PSD
    freq, psd = compute_psd(acc_test, fs)
    
    # 分析人体敏感频段
    bands_result = analyze_human_sensitive_bands(freq, psd)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(freq, psd, 'b-', linewidth=1, label='PSD')
    
    # 标注敏感频段
    ax.axvspan(2, 6, alpha=0.2, color='red', label='2-6 Hz (内脏/脊椎)')
    ax.axvspan(8, 12, alpha=0.2, color='orange', label='8-12 Hz')
    ax.axvspan(3, 5, alpha=0.3, color='yellow', label='3-5 Hz (座椅难隔振)')
    
    ax.set_xlabel('频率 [Hz]')
    ax.set_ylabel('PSD [(m/s²)²/Hz]')
    ax.set_title('骨盆加速度功率谱密度（示例）')
    ax.set_xlim([0, 20])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印结果
    print('=== 人体敏感频段能量分布 ===')
    for band_name, info in bands_result.items():
        print(f'\n{band_name}:')
        print(f"  频率范围: {info['freq_range'][0]}-{info['freq_range'][1]} Hz")
        print(f"  RMS加速度: {info['rms']:.4f} m/s²")
        print(f"  主导频率: {info['dominant_freq']:.2f} Hz")
