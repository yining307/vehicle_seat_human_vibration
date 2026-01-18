"""
Monte Carlo不确定性分析模块

目的：
研究人体参数不确定性对舒适性的影响（创新点C）

方法：
1. 基于文献数据，为人体质量、刚度、阻尼建立变化范围
2. 随机抽样生成多组参数
3. 对每组参数运行完整仿真
4. 统计分析舒适性指标的分布
"""

import numpy as np

# tqdm是可选依赖，用于显示进度条
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


class MonteCarloAnalyzer:
    """
    Monte Carlo仿真分析器
    
    功能：
    - 生成随机参数样本
    - 批量运行仿真
    - 统计分析结果
    """
    
    def __init__(self, base_params, uncertainty_config=None):
        """
        初始化分析器
        
        参数：
            base_params: 基准参数字典
            uncertainty_config: 不确定性配置（如果为None则使用默认）
        """
        self.base_params = base_params.copy()
        
        if uncertainty_config is None:
            uncertainty_config = self.get_default_uncertainty()
        
        self.uncertainty_config = uncertainty_config
        
    @staticmethod
    def get_default_uncertainty():
        """
        获取默认人体参数不确定性配置
        
        来源说明：
        - 人体质量：按成年人体重正态分布（均值70kg，变异系数15%）
        - 刚度/阻尼：基于文献中不同个体的参数范围（±20%）
        
        返回：
            config: 不确定性配置字典
        """
        return {
            # 人体质量参数（按比例分配总体重）
            'm_p': {'type': 'normal', 'std_ratio': 0.15},  # 骨盆质量，变异系数15%
            'm_h': {'type': 'normal', 'std_ratio': 0.15},  # 头躯干质量，变异系数15%
            
            # 人体刚度参数
            'k_p': {'type': 'uniform', 'variation': 0.20},  # ±20%变化
            'k_h': {'type': 'uniform', 'variation': 0.20},
            
            # 人体阻尼参数
            'c_p': {'type': 'uniform', 'variation': 0.25},  # ±25%变化
            'c_h': {'type': 'uniform', 'variation': 0.25},
        }
    
    def generate_samples(self, n_samples, seed=None):
        """
        生成随机参数样本
        
        参数：
            n_samples: 样本数量
            seed: 随机种子
            
        返回：
            samples: 参数样本列表，每个元素是一个完整的参数字典
        """
        if seed is not None:
            np.random.seed(seed)
        
        samples = []
        
        for i in range(n_samples):
            # 复制基准参数
            params = self.base_params.copy()
            
            # 对每个不确定参数添加随机扰动
            for param_name, config in self.uncertainty_config.items():
                base_value = self.base_params[param_name]
                
                if config['type'] == 'normal':
                    # 正态分布：均值=基准值，标准差=变异系数*均值
                    std = base_value * config['std_ratio']
                    params[param_name] = np.random.normal(base_value, std)
                    # 确保为正
                    params[param_name] = max(params[param_name], base_value * 0.5)
                    
                elif config['type'] == 'uniform':
                    # 均匀分布：[基准值*(1-变化率), 基准值*(1+变化率)]
                    variation = config['variation']
                    lower = base_value * (1 - variation)
                    upper = base_value * (1 + variation)
                    params[param_name] = np.random.uniform(lower, upper)
            
            samples.append(params)
        
        return samples
    
    def run_batch_simulation(self, samples, simulator_func, show_progress=True):
        """
        批量运行仿真
        
        参数：
            samples: 参数样本列表
            simulator_func: 仿真函数，输入参数字典，返回结果字典
            show_progress: 是否显示进度条
            
        返回：
            results: 结果列表，每个元素对应一个样本的仿真结果
        """
        results = []
        
        # 使用tqdm显示进度条（如果安装了的话）
        if show_progress and HAS_TQDM:
            iterator = tqdm(samples, desc='Monte Carlo仿真')
        else:
            iterator = samples
            if show_progress:
                print(f'开始Monte Carlo仿真，共{len(samples)}个样本...')
        
        for i, params in enumerate(iterator):
            try:
                result = simulator_func(params)
                results.append(result)
            except Exception as e:
                print(f'警告：仿真失败，跳过此样本。错误：{e}')
                results.append(None)
        
        # 过滤掉失败的样本
        results = [r for r in results if r is not None]
        
        return results
    
    @staticmethod
    def analyze_results(results, metric_keys=['a_w_rms', 'VDV']):
        """
        统计分析结果
        
        参数：
            results: 结果列表
            metric_keys: 要分析的指标名称列表
            
        返回：
            statistics: 统计结果字典
        """
        statistics = {}
        
        for key in metric_keys:
            # 提取该指标的所有值
            values = np.array([r[key] for r in results if key in r])
            
            if len(values) == 0:
                continue
            
            # 计算统计量
            statistics[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values),
                'percentile_5': np.percentile(values, 5),
                'percentile_95': np.percentile(values, 95),
                'values': values  # 保留原始数据用于绘图
            }
        
        return statistics


# 快速测试代码
if __name__ == '__main__':
    from src.model.vehicle_5dof import Vehicle5DOF
    
    # 创建分析器
    base_params = Vehicle5DOF.get_default_params()
    analyzer = MonteCarloAnalyzer(base_params)
    
    # 生成10个样本
    samples = analyzer.generate_samples(n_samples=10, seed=42)
    
    print('=== Monte Carlo样本生成示例 ===')
    print(f'生成样本数: {len(samples)}')
    print('\n前3个样本的人体参数：')
    for i, params in enumerate(samples[:3]):
        print(f'\n样本 {i+1}:')
        print(f"  骨盆质量 m_p: {params['m_p']:.2f} kg")
        print(f"  头躯干质量 m_h: {params['m_h']:.2f} kg")
        print(f"  骨盆刚度 k_p: {params['k_p']:.0f} N/m")
        print(f"  骨盆阻尼 c_p: {params['c_p']:.0f} N·s/m")
    
    # 模拟结果统计
    dummy_results = [
        {'a_w_rms': 0.5 + 0.1*np.random.randn(), 'VDV': 0.8 + 0.15*np.random.randn()}
        for _ in range(100)
    ]
    
    stats = MonteCarloAnalyzer.analyze_results(dummy_results)
    
    print('\n=== 统计分析示例 ===')
    for metric, stat in stats.items():
        print(f'\n{metric}:')
        print(f"  均值: {stat['mean']:.4f}")
        print(f"  标准差: {stat['std']:.4f}")
        print(f"  5%-95%区间: [{stat['percentile_5']:.4f}, {stat['percentile_95']:.4f}]")
