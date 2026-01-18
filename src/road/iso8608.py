"""
ISO 8608 随机路面生成模块

功能：
1. 根据ISO 8608标准生成不同等级的随机路面高程剖面
2. 支持车速映射，将空间域路面转换为时间域激励
3. 支持PSD验证

作者：车辆振动分析项目组
"""

import numpy as np


class RoadProfile:
    """
    ISO 8608路面生成类
    
    属性说明：
        road_class: 路面等级，'A'-'H'（A最好，H最差）
        Gq_n0: 空间PSD值 [m^3]，在参考频率n0处
        n0: 参考空间频率 [cycles/m]，默认0.1
        w: PSD指数（斜率），默认2.0
    """
    
    # ISO 8608路面等级对应的Gq(n0)值 [m^3]
    # 参考频率 n0 = 0.1 cycles/m
    ROAD_CLASS_GQ = {
        'A': 16e-6,   # 非常好的路面（高速公路）
        'B': 64e-6,   # 好路面
        'C': 256e-6,  # 一般路面
        'D': 1024e-6, # 差路面
        'E': 4096e-6, # 很差路面
        'F': 16384e-6,
        'G': 65536e-6,
        'H': 262144e-6  # 极差路面
    }
    
    def __init__(self, road_class='C', n0=0.1, w=2.0):
        """
        初始化路面生成器
        
        参数：
            road_class: 路面等级 'A'-'H'，默认'C'（一般路面）
            n0: 参考空间频率 [cycles/m]，默认0.1
            w: PSD斜率，默认2.0（符合ISO 8608）
        """
        self.road_class = road_class.upper()
        self.Gq_n0 = self.ROAD_CLASS_GQ[self.road_class]
        self.n0 = n0
        self.w = w
        
    def generate_profile(self, length=200.0, dx=0.01, n_min=0.01, n_max=10.0, seed=None):
        """
        生成空间域路面高程剖面 q(x)
        
        使用频域叠加法（谐波叠加）生成随机路面
        
        参数：
            length: 路面长度 [m]，默认200米
            dx: 空间采样间隔 [m]，默认0.01米
            n_min: 最小空间频率 [cycles/m]，默认0.01
            n_max: 最大空间频率 [cycles/m]，默认10.0
            seed: 随机种子，用于复现结果
            
        返回：
            x: 空间坐标数组 [m]
            q: 路面高程数组 [m]
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 生成空间坐标
        x = np.arange(0, length, dx)
        N = len(x)
        
        # 计算空间频率间隔
        dn = 1.0 / length
        
        # 生成空间频率网格（只取正频率）
        n_vec = np.arange(n_min, n_max, dn)
        
        # 计算每个频率的PSD值：Gq(n) = Gq(n0) * (n/n0)^(-w)
        Gq = self.Gq_n0 * (n_vec / self.n0) ** (-self.w)
        
        # 计算幅值：A_k = sqrt(2 * Gq(n_k) * Δn)
        A = np.sqrt(2.0 * Gq * dn)
        
        # 随机相位 [0, 2π]
        phi = np.random.uniform(0, 2 * np.pi, len(n_vec))
        
        # 谐波叠加：q(x) = Σ A_k * cos(2π * n_k * x + φ_k)
        q = np.zeros(N)
        for i, (n_k, A_k, phi_k) in enumerate(zip(n_vec, A, phi)):
            q += A_k * np.cos(2 * np.pi * n_k * x + phi_k)
        
        # 去除均值（路面高程相对量）
        q -= np.mean(q)
        
        return x, q
    
    def spatial_to_time(self, x, q, velocity):
        """
        车速映射：将空间域路面转换为时间域激励（创新点A）
        
        原理：x = v * t，因此 q(x) → z_r(t) = q(v*t)
        
        参数：
            x: 空间坐标数组 [m]
            q: 路面高程数组 [m]
            velocity: 车速 [m/s]
            
        返回：
            t: 时间数组 [s]
            z_r: 时间域路面激励 [m]
            dz_r_dt: 路面激励的时间导数（速度） [m/s]
        """
        # 计算时间：t = x / v
        t = x / velocity
        
        # 时间域路面高程就是原始q(x)
        z_r = q.copy()
        
        # 计算时间步长
        dt = np.mean(np.diff(t))
        
        # 用梯度法计算路面速度：dz_r/dt
        dz_r_dt = np.gradient(z_r, dt)
        
        return t, z_r, dz_r_dt
    
    def verify_psd(self, x, q):
        """
        验证生成的路面PSD是否符合ISO 8608标准
        
        参数：
            x: 空间坐标 [m]
            q: 路面高程 [m]
            
        返回：
            n_est: 估计的空间频率数组 [cycles/m]
            Gq_est: 估计的PSD [m^3]
            Gq_theory: 理论PSD [m^3]
        """
        dx = np.mean(np.diff(x))
        N = len(q)
        
        # FFT计算PSD
        Q = np.fft.fft(q)
        Gq_est = (2.0 / N) * np.abs(Q) ** 2 / dx
        
        # 空间频率
        n_fft = np.fft.fftfreq(N, dx)
        
        # 只取正频率
        pos_mask = n_fft > 0
        n_est = n_fft[pos_mask]
        Gq_est = Gq_est[pos_mask]
        
        # 理论PSD
        Gq_theory = self.Gq_n0 * (n_est / self.n0) ** (-self.w)
        
        return n_est, Gq_est, Gq_theory


# 快速测试代码（仅当直接运行此文件时执行）
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    # 创建C级路面
    road = RoadProfile(road_class='C')
    
    # 生成200米路面，采样间隔1cm
    x, q = road.generate_profile(length=200, dx=0.01, seed=42)
    
    # 验证PSD
    n_est, Gq_est, Gq_theory = road.verify_psd(x, q)
    
    # 绘图
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    # 路面剖面
    axes[0].plot(x, q * 1000)  # 转换为mm
    axes[0].set_xlabel('距离 [m]')
    axes[0].set_ylabel('路面高程 [mm]')
    axes[0].set_title(f'ISO 8608 {road.road_class}级路面剖面')
    axes[0].grid(True)
    
    # PSD验证
    axes[1].loglog(n_est, Gq_est, 'b-', alpha=0.5, label='生成的PSD')
    axes[1].loglog(n_est, Gq_theory, 'r--', linewidth=2, label='理论PSD')
    axes[1].set_xlabel('空间频率 [cycles/m]')
    axes[1].set_ylabel('PSD [m³]')
    axes[1].set_title('PSD验证')
    axes[1].legend()
    axes[1].grid(True, which='both')
    
    plt.tight_layout()
    plt.show()
    
    print(f'路面等级: {road.road_class}')
    print(f'路面长度: {x[-1]:.1f} m')
    print(f'RMS高度: {np.std(q)*1000:.2f} mm')
