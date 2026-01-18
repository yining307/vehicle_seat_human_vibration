"""
Monte Carlo批量仿真脚本

用途：
- 研究人体参数不确定性对舒适性的影响（创新点C）
- 生成统计分布图
- 分析不同车速下舒适性指标的置信区间
- 实时显示仿真进度和统计结果
- 自动保存统计结果表格到 results/ 文件夹

运行方式：
    python scripts/run_monte_carlo.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# 配置matplotlib中文显示（Windows系统）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.road.iso8608 import RoadProfile
from src.model.vehicle_5dof import Vehicle5DOF
from src.comfort.iso2631 import evaluate_comfort
from src.analysis.monte_carlo import MonteCarloAnalyzer


def simulate_one_case(params, road_class='C', velocity_kmh=60, duration=10, fs=500):
    """
    单个参数组合的仿真函数
    
    参数：
        params: 车辆-人体参数字典
        road_class: 路面等级
        velocity_kmh: 车速 [km/h]
        duration: 仿真时长 [s]
        fs: 采样频率 [Hz]
        
    返回：
        result: 结果字典，包含舒适性指标
    """
    velocity = velocity_kmh / 3.6
    
    # 生成路面
    road = RoadProfile(road_class=road_class)
    road_length = velocity * duration * 1.5
    x, q = road.generate_profile(length=road_length, dx=0.01)
    t_road, z_r, dz_r_dt = road.spatial_to_time(x, q, velocity)
    
    # 创建插值函数
    z_r_func = interp1d(t_road, z_r, kind='linear', fill_value='extrapolate')
    dz_r_dt_func = interp1d(t_road, dz_r_dt, kind='linear', fill_value='extrapolate')
    
    # 5DOF仿真
    model = Vehicle5DOF(params)
    t_eval = np.arange(0, duration, 1.0/fs)
    sol = model.simulate([0, duration], z_r_func, dz_r_dt_func, t_eval=t_eval)
    
    # 提取骨盆加速度
    t, a_p = model.extract_pelvis_acceleration(sol, z_r_func, dz_r_dt_func)
    
    # 舒适性评价
    a_w, metrics = evaluate_comfort(a_p, fs)
    
    result = {
        'a_w_rms': metrics['a_w_rms'],
        'VDV': metrics['VDV'],
        'crest_factor': metrics['crest_factor'],
        'params': params
    }
    
    return result


def save_statistics_table(stats, n_results, road_class, velocity_kmh, duration, output_dir):
    """
    保存统计结果表格到文件
    
    参数：
        stats: 统计结果字典
        n_results: 样本数
        road_class: 路面等级
        velocity_kmh: 车速
        duration: 仿真时长
        output_dir: 输出目录
    """
    # 保存为txt格式（制表符分隔，便于复制到Word）
    stats_txt_path = os.path.join(output_dir, 'monte_carlo_stats.txt')
    with open(stats_txt_path, 'w', encoding='utf-8') as f:
        f.write('='*80 + '\n')
        f.write('Monte Carlo 舒适性指标统计结果\n')
        f.write('='*80 + '\n')
        f.write(f'样本数: {n_results}\n')
        f.write(f'路面等级: {road_class}\n')
        f.write(f'车速: {velocity_kmh} km/h\n')
        f.write(f'仿真时长: {duration} s\n')
        f.write('='*80 + '\n\n')
        
        # 表头
        f.write(f"{'指标':<15}\t{'均值':<12}\t{'标准差':<12}\t{'中位数':<12}\t"
                f"{'最小值':<12}\t{'最大值':<12}\t{'P5':<12}\t{'P95':<12}\n")
        f.write('-'*120 + '\n')
        
        # 数据行
        for metric, stat in stats.items():
            f.write(
                f"{metric:<15}\t{stat['mean']:<12.6f}\t{stat['std']:<12.6f}\t{stat['median']:<12.6f}\t"
                f"{stat['min']:<12.6f}\t{stat['max']:<12.6f}\t{stat['percentile_5']:<12.6f}\t"
                f"{stat['percentile_95']:<12.6f}\n"
            )
        
        f.write('='*80 + '\n')
        f.write('\n注：P5和P95为5%和95%分位数，构成90%置信区间\n')
    
    # 保存为CSV格式（便于Excel打开）
    stats_csv_path = os.path.join(output_dir, 'monte_carlo_stats.csv')
    with open(stats_csv_path, 'w', encoding='utf-8-sig') as f:  # utf-8-sig让Excel正确识别中文
        f.write('指标,均值,标准差,中位数,最小值,最大值,P5分位数,P95分位数,90%置信区间\n')
        for metric, stat in stats.items():
            confidence_interval = f"[{stat['percentile_5']:.6f}, {stat['percentile_95']:.6f}]"
            f.write(
                f"{metric},{stat['mean']:.6f},{stat['std']:.6f},{stat['median']:.6f},"
                f"{stat['min']:.6f},{stat['max']:.6f},{stat['percentile_5']:.6f},"
                f"{stat['percentile_95']:.6f},{confidence_interval}\n"
            )
    
    return stats_txt_path, stats_csv_path


def main():
    """主函数"""
    
    print('='*60)
    print('  Monte Carlo不确定性分析')
    print('='*60)
    
    # ========== 1. 参数设置 ==========
    n_samples = 50        # Monte Carlo样本数（建议50-200）
    road_class = 'C'      # 路面等级
    velocity_kmh = 60     # 车速 [km/h]
    duration = 10         # 仿真时长 [s]
    
    print(f'\nMonte Carlo参数：')
    print(f'  样本数: {n_samples}')
    print(f'  路面等级: {road_class}')
    print(f'  车速: {velocity_kmh} km/h')
    print(f'  仿真时长: {duration} s')
    
    # ========== 2. 生成随机样本 ==========
    print('\n生成人体参数样本...')
    base_params = Vehicle5DOF.get_default_params()
    analyzer = MonteCarloAnalyzer(base_params)
    samples = analyzer.generate_samples(n_samples=n_samples, seed=42)
    
    print(f'  基准参数：m_p={base_params["m_p"]} kg, k_p={base_params["k_p"]} N/m')
    print(f'  生成{len(samples)}个随机样本')
    
    # ========== 3. 批量仿真（实时显示进度） ==========
    print('\n开始批量仿真...')
    
    def simulator(params):
        return simulate_one_case(params, road_class, velocity_kmh, duration)
    
    # show_progress=True 会尝试使用tqdm显示进度条，如果没有tqdm会显示简单文本进度
    results = analyzer.run_batch_simulation(samples, simulator, show_progress=True)
    
    print(f'\n成功完成{len(results)}个仿真')
    
    # ========== 4. 统计分析并实时显示 ==========
    print('\n' + '='*60)
    print('  统计分析结果')
    print('='*60)
    
    stats = MonteCarloAnalyzer.analyze_results(results)
    
    # 在控制台打印详细统计结果
    for metric, stat in stats.items():
        print(f'\n【{metric}】')
        print(f"  均值 ± 标准差: {stat['mean']:.6f} ± {stat['std']:.6f}")
        print(f"  中位数: {stat['median']:.6f}")
        print(f"  最小值: {stat['min']:.6f}")
        print(f"  最大值: {stat['max']:.6f}")
        print(f"  90%置信区间: [{stat['percentile_5']:.6f}, {stat['percentile_95']:.6f}]")
    
    # ========== 5. 保存统计结果表格 ==========
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    stats_txt_path, stats_csv_path = save_statistics_table(
        stats, len(results), road_class, velocity_kmh, duration, output_dir
    )
    
    print('\n' + '='*60)
    print('  统计结果已保存')
    print('='*60)
    print(f'  TXT格式（可复制到Word）: {stats_txt_path}')
    print(f'  CSV格式（可用Excel打开）: {stats_csv_path}')
    
    # ========== 6. 结果可视化 ==========
    print('\n生成统计图...')
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 6.1 a_w,rms 直方图
    ax = axes[0, 0]
    values = stats['a_w_rms']['values']
    ax.hist(values, bins=20, edgecolor='black', alpha=0.7)
    ax.axvline(stats['a_w_rms']['mean'], color='r', linestyle='--', 
               linewidth=2, label=f"均值: {stats['a_w_rms']['mean']:.4f}")
    ax.set_xlabel('a_w,rms [m/s²]')
    ax.set_ylabel('频数')
    ax.set_title('加权均方根加速度分布')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6.2 VDV 直方图
    ax = axes[0, 1]
    values = stats['VDV']['values']
    ax.hist(values, bins=20, edgecolor='black', alpha=0.7, color='orange')
    ax.axvline(stats['VDV']['mean'], color='r', linestyle='--', 
               linewidth=2, label=f"均值: {stats['VDV']['mean']:.4f}")
    ax.set_xlabel('VDV [m/s^1.75]')
    ax.set_ylabel('频数')
    ax.set_title('振动剂量值分布')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6.3 a_w,rms 箱线图
    ax = axes[1, 0]
    try:
        # Matplotlib 3.9+ 使用 tick_labels
        ax.boxplot([stats['a_w_rms']['values']], tick_labels=['a_w,rms'])
    except TypeError:
        # 旧版本使用 labels
        ax.boxplot([stats['a_w_rms']['values']], labels=['a_w,rms'])
    ax.set_ylabel('a_w,rms [m/s²]')
    ax.set_title('加权均方根加速度箱线图')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 6.4 散点图：a_w,rms vs VDV
    ax = axes[1, 1]
    ax.scatter(stats['a_w_rms']['values'], stats['VDV']['values'], alpha=0.6)
    ax.set_xlabel('a_w,rms [m/s²]')
    ax.set_ylabel('VDV [m/s^1.75]')
    ax.set_title('a_w,rms 与 VDV 相关性')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Monte Carlo统计结果 (n={len(results)}, 路面{road_class}, {velocity_kmh} km/h)', 
                 fontsize=14, y=1.00)
    plt.tight_layout()
    
    # 保存图片
    output_path = os.path.join(output_dir, 'monte_carlo_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'  统计分布图: {output_path}')
    
    plt.show()
    
    print('\n' + '='*60)
    print('  Monte Carlo分析完成！')
    print('='*60)


if __name__ == '__main__':
    main()
