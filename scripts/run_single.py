"""
单次仿真运行脚本

用途：
- 验证模型是否正常工作
- 生成典型工况下的时域响应图
- 为报告提供基础结果图

运行方式：
    python scripts/run_single.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# 配置matplotlib中文显示（Windows系统）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.road.iso8608 import RoadProfile
from src.model.vehicle_5dof import Vehicle5DOF
from src.comfort.iso2631 import evaluate_comfort, comfort_level_description
from src.analysis.frequency_analysis import compute_psd, analyze_human_sensitive_bands


def main():
    """主函数"""
    
    print('='*60)
    print('  5DOF车-座椅-人体垂向振动仿真')
    print('='*60)
    
    # ========== 1. 参数设置 ==========
    road_class = 'C'      # 路面等级（A-H）
    velocity_kmh = 60     # 车速 [km/h]
    duration = 10         # 仿真时长 [s]
    fs = 500              # 采样频率 [Hz]
    
    velocity = velocity_kmh / 3.6  # 转换为 m/s
    
    print(f'\n仿真参数：')
    print(f'  路面等级: {road_class}')
    print(f'  车速: {velocity_kmh} km/h ({velocity:.2f} m/s)')
    print(f'  仿真时长: {duration} s')
    print(f'  采样频率: {fs} Hz')
    
    # ========== 2. 生成路面激励 ==========
    print('\n生成ISO 8608路面...')
    road = RoadProfile(road_class=road_class)
    
    # 生成足够长的路面（距离 = 车速 * 时间）
    road_length = velocity * duration * 1.5  # 多生成50%以防万一
    x, q = road.generate_profile(length=road_length, dx=0.01, seed=42)
    
    # 车速映射到时间域
    t_road, z_r, dz_r_dt = road.spatial_to_time(x, q, velocity)
    
    # 截取仿真时长
    t_eval = np.arange(0, duration, 1.0/fs)
    
    # 创建插值函数（供ODE求解器调用）
    z_r_func = interp1d(t_road, z_r, kind='linear', fill_value='extrapolate')
    dz_r_dt_func = interp1d(t_road, dz_r_dt, kind='linear', fill_value='extrapolate')
    
    print(f'  路面长度: {road_length:.1f} m')
    print(f'  路面RMS高度: {np.std(q)*1000:.2f} mm')
    
    # ========== 3. 5DOF动力学仿真 ==========
    print('\n开始5DOF动力学仿真...')
    model = Vehicle5DOF()
    
    sol = model.simulate(
        t_span=[0, duration],
        z_r_func=z_r_func,
        dz_r_dt_func=dz_r_dt_func,
        t_eval=t_eval
    )
    
    # 提取骨盆加速度
    t, a_p = model.extract_pelvis_acceleration(sol, z_r_func, dz_r_dt_func)
    
    print(f'  仿真完成，时间点数: {len(t)}')
    print(f'  骨盆加速度RMS: {np.std(a_p):.4f} m/s²')
    
    # ========== 4. ISO 2631舒适性评价 ==========
    print('\n进行ISO 2631舒适性评价...')
    a_w, metrics = evaluate_comfort(a_p, fs)
    
    print(f'\n舒适性指标：')
    print(f'  加权均方根 a_w,rms: {metrics["a_w_rms"]:.4f} m/s²')
    print(f'  振动剂量值 VDV: {metrics["VDV"]:.4f} m/s^1.75')
    print(f'  峰值因子: {metrics["crest_factor"]:.2f}')
    print(f'  舒适性等级: {comfort_level_description(metrics["a_w_rms"])}')
    
    # ========== 5. 频域分析（人体敏感频段） ==========
    print('\n进行频域分析...')
    freq, psd = compute_psd(a_p, fs)
    bands_result = analyze_human_sensitive_bands(freq, psd)
    
    print(f'\n人体敏感频段能量分布：')
    for band_name, info in bands_result.items():
        if band_name != '0-20_Hz':  # 只显示关键频段
            f_min, f_max = info['freq_range']
            print(f'  {band_name.replace("_", " ")}: {info["rms"]:.4f} m/s² (主频: {info["dominant_freq"]:.2f} Hz)')
    
    # ========== 6. 结果可视化 ==========
    print('\n生成结果图...')
    
    fig = plt.figure(figsize=(14, 10))
    
    # 6.1 路面激励
    ax1 = plt.subplot(5, 2, (1, 2))
    ax1.plot(t, z_r_func(t) * 1000, 'b-', linewidth=0.5)
    ax1.set_ylabel('路面高程 [mm]')
    ax1.set_title(f'ISO 8608 {road_class}级路面激励 (车速{velocity_kmh} km/h)')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, duration])
    
    # 6.2 位移响应
    ax2 = plt.subplot(5, 2, (3, 4))
    ax2.plot(t, sol.y[1, :] * 1000, label='车身', linewidth=1)
    ax2.plot(t, sol.y[2, :] * 1000, label='座椅', linewidth=1, alpha=0.8)
    ax2.plot(t, sol.y[3, :] * 1000, label='骨盆', linewidth=1, alpha=0.8)
    ax2.set_ylabel('位移 [mm]')
    ax2.set_title('位移响应')
    ax2.legend(loc='upper right', ncol=3)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, duration])
    
    # 6.3 骨盆加速度（原始）
    ax3 = plt.subplot(5, 2, 5)
    ax3.plot(t, a_p, 'g-', linewidth=0.8)
    ax3.set_ylabel('加速度 [m/s²]')
    ax3.set_title(f'骨盆加速度（原始）- RMS: {np.std(a_p):.4f} m/s²')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim([0, duration])
    
    # 6.4 骨盆加速度（加权）
    ax4 = plt.subplot(5, 2, 7)
    ax4.plot(t, a_w, 'r-', linewidth=0.8)
    ax4.set_xlabel('时间 [s]')
    ax4.set_ylabel('加速度 [m/s²]')
    ax4.set_title(f'骨盆加速度（Wk加权）- a_w,rms: {metrics["a_w_rms"]:.4f} m/s²')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, duration])
    
    # 6.5 骨盆加速度频谱（PSD）
    ax5 = plt.subplot(5, 2, 6)
    ax5.semilogy(freq, psd, 'b-', linewidth=1)
    # 标注人体敏感频段
    ax5.axvspan(2, 6, alpha=0.15, color='red', label='2-6 Hz (内脏/脊椎)')
    ax5.axvspan(8, 12, alpha=0.15, color='orange', label='8-12 Hz')
    ax5.axvspan(3, 5, alpha=0.25, color='yellow', label='3-5 Hz (座椅难隔振)')
    ax5.set_xlabel('频率 [Hz]')
    ax5.set_ylabel('PSD [(m/s²)²/Hz]')
    ax5.set_title('骨盆加速度功率谱密度')
    ax5.set_xlim([0, 20])
    ax5.legend(loc='upper right', fontsize=8)
    ax5.grid(True, alpha=0.3, which='both')
    
    # 6.6 频段能量对比（柱状图）
    ax6 = plt.subplot(5, 2, 8)
    band_names = ['2-6 Hz', '3-5 Hz', '8-12 Hz']
    band_rms = [
        bands_result['2-6_Hz']['rms'],
        bands_result['3-5_Hz']['rms'],
        bands_result['8-12_Hz']['rms']
    ]
    colors = ['red', 'yellow', 'orange']
    bars = ax6.bar(band_names, band_rms, color=colors, alpha=0.6, edgecolor='black')
    ax6.set_ylabel('RMS加速度 [m/s²]')
    ax6.set_title('人体敏感频段能量分布')
    ax6.grid(True, alpha=0.3, axis='y')
    # 在柱子上标注数值
    for bar, rms_val in zip(bars, band_rms):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{rms_val:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    # 6.7 加权加速度频谱
    ax7 = plt.subplot(5, 2, (9, 10))
    freq_w, psd_w = compute_psd(a_w, fs)
    ax7.semilogy(freq_w, psd_w, 'r-', linewidth=1)
    ax7.set_xlabel('频率 [Hz]')
    ax7.set_ylabel('PSD [(m/s²)²/Hz]')
    ax7.set_title('Wk加权后骨盆加速度功率谱密度')
    ax7.set_xlim([0, 20])
    ax7.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    # 保存图片
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'single_simulation.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'\n结果图已保存: {output_path}')
    
    plt.show()
    
    print('\n仿真完成！')


if __name__ == '__main__':
    main()
