"""
5自由度垂向振动模型

模型结构（从下到上）：
1. 轮胎质量 m_t (非簧载质量)
2. 车身质量 m_b (簧载质量)
3. 座椅质量 m_s
4. 骨盆质量 m_p (人体下部)
5. 头/躯干质量 m_h (人体上部)

弹簧-阻尼连接：
- 轮胎: k_t, c_t
- 悬架: k_s, c_s
- 座椅: k_seat, c_seat
- 人体下部: k_p, c_p
- 人体上部: k_h, c_h
"""

import numpy as np
from scipy.integrate import solve_ivp


class Vehicle5DOF:
    """
    5DOF垂向振动系统
    
    状态变量：x = [z_t, z_b, z_s, z_p, z_h, v_t, v_b, v_s, v_p, v_h]^T
    其中 z 是位移，v 是速度
    """
    
    def __init__(self, params=None):
        """
        初始化5DOF模型
        
        参数：
            params: 参数字典，如果为None则使用默认值
        """
        if params is None:
            params = self.get_default_params()
        
        # 质量 [kg]
        self.m_t = params['m_t']  # 轮胎质量
        self.m_b = params['m_b']  # 车身质量
        self.m_s = params['m_s']  # 座椅质量
        self.m_p = params['m_p']  # 骨盆质量
        self.m_h = params['m_h']  # 头/躯干质量
        
        # 刚度 [N/m]
        self.k_t = params['k_t']      # 轮胎刚度
        self.k_s = params['k_s']      # 悬架刚度
        self.k_seat = params['k_seat'] # 座椅刚度
        self.k_p = params['k_p']      # 人体下部刚度
        self.k_h = params['k_h']      # 人体上部刚度
        
        # 阻尼 [N·s/m]
        self.c_t = params['c_t']      # 轮胎阻尼
        self.c_s = params['c_s']      # 悬架阻尼
        self.c_seat = params['c_seat'] # 座椅阻尼
        self.c_p = params['c_p']      # 人体下部阻尼
        self.c_h = params['c_h']      # 人体上部阻尼
        
    @staticmethod
    def get_default_params():
        """
        获取默认参数
        
        参数来源说明：
        - 车辆参数：典型四分之一车模型
        - 人体参数：基于ISO 5982和文献（2质量人体模型）
        
        固有频率估算（简化单自由度近似）：
        - 车身悬架系统：f_b ≈ 1/(2π)·sqrt(k_s/m_b) ≈ 1.3 Hz
        - 座椅-人体系统：f_seat ≈ 1/(2π)·sqrt(k_seat/(m_s+m_p+m_h)) ≈ 2.3 Hz
        - 人体下部（骨盆）：f_p ≈ 1/(2π)·sqrt(k_p/m_p) ≈ 4.0 Hz（处于人体敏感区2-6Hz）
        - 人体上部：f_h ≈ 1/(2π)·sqrt(k_h/m_h) ≈ 3.6 Hz
        注：实际5DOF耦合系统的固有频率会略有偏移，需通过特征值分析获得精确值
        
        返回：
            params: 参数字典
        """
        return {
            # 质量 [kg]
            'm_t': 40.0,    # 轮胎质量
            'm_b': 300.0,   # 车身质量（1/4车）
            'm_s': 20.0,    # 座椅质量
            'm_p': 40.0,    # 骨盆质量（人体下部，约占体重60%）
            'm_h': 30.0,    # 头/躯干质量（人体上部，约占体重40%）
            
            # 刚度 [N/m]
            'k_t': 200000.0,  # 轮胎刚度
            'k_s': 20000.0,   # 悬架刚度
            'k_seat': 15000.0, # 座椅刚度
            'k_p': 25000.0,   # 人体下部刚度（骨盆-座椅）
            'k_h': 15000.0,   # 人体上部刚度（头-骨盆）
            
            # 阻尼 [N·s/m]
            'c_t': 50.0,     # 轮胎阻尼
            'c_s': 1500.0,   # 悬架阻尼
            'c_seat': 500.0, # 座椅阻尼
            'c_p': 1000.0,   # 人体下部阻尼
            'c_h': 800.0,    # 人体上部阻尼
        }
    
    def equations_of_motion(self, t, x, z_r_func, dz_r_dt_func):
        """
        运动方程（状态空间形式）
        
        dx/dt = f(t, x, u)
        
        参数：
            t: 当前时间 [s]
            x: 状态向量 [z_t, z_b, z_s, z_p, z_h, v_t, v_b, v_s, v_p, v_h]
            z_r_func: 路面激励函数 z_r(t)
            dz_r_dt_func: 路面速度函数 dz_r/dt(t)
            
        返回：
            dx_dt: 状态导数
        """
        # 解包状态变量
        z_t, z_b, z_s, z_p, z_h = x[0:5]   # 位移
        v_t, v_b, v_s, v_p, v_h = x[5:10]  # 速度
        
        # 获取路面激励
        z_r = z_r_func(t)
        dz_r_dt = dz_r_dt_func(t)
        
        # 计算各质量加速度（由牛顿第二定律推导）
        
        # 轮胎加速度
        # F_t = k_t*(z_r - z_t) + c_t*(dz_r_dt - v_t) - k_s*(z_t - z_b) - c_s*(v_t - v_b)
        a_t = (1.0 / self.m_t) * (
            self.k_t * (z_r - z_t) + self.c_t * (dz_r_dt - v_t)
            - self.k_s * (z_t - z_b) - self.c_s * (v_t - v_b)
        )
        
        # 车身加速度
        # F_b = k_s*(z_t - z_b) + c_s*(v_t - v_b) - k_seat*(z_b - z_s) - c_seat*(v_b - v_s)
        a_b = (1.0 / self.m_b) * (
            self.k_s * (z_t - z_b) + self.c_s * (v_t - v_b)
            - self.k_seat * (z_b - z_s) - self.c_seat * (v_b - v_s)
        )
        
        # 座椅加速度
        # F_s = k_seat*(z_b - z_s) + c_seat*(v_b - v_s) - k_p*(z_s - z_p) - c_p*(v_s - v_p)
        a_s = (1.0 / self.m_s) * (
            self.k_seat * (z_b - z_s) + self.c_seat * (v_b - v_s)
            - self.k_p * (z_s - z_p) - self.c_p * (v_s - v_p)
        )
        
        # 骨盆加速度（评价点！）
        # F_p = k_p*(z_s - z_p) + c_p*(v_s - v_p) - k_h*(z_p - z_h) - c_h*(v_p - v_h)
        a_p = (1.0 / self.m_p) * (
            self.k_p * (z_s - z_p) + self.c_p * (v_s - v_p)
            - self.k_h * (z_p - z_h) - self.c_h * (v_p - v_h)
        )
        
        # 头/躯干加速度
        # F_h = k_h*(z_p - z_h) + c_h*(v_p - v_h)
        a_h = (1.0 / self.m_h) * (
            self.k_h * (z_p - z_h) + self.c_h * (v_p - v_h)
        )
        
        # 组装状态导数：dx/dt = [v; a]
        dx_dt = np.zeros(10)
        dx_dt[0:5] = [v_t, v_b, v_s, v_p, v_h]  # dz/dt = v
        dx_dt[5:10] = [a_t, a_b, a_s, a_p, a_h] # dv/dt = a
        
        return dx_dt
    
    def simulate(self, t_span, z_r_func, dz_r_dt_func, t_eval=None, x0=None):
        """
        时域仿真
        
        参数：
            t_span: 时间范围 [t_start, t_end]
            z_r_func: 路面激励函数 z_r(t)
            dz_r_dt_func: 路面速度函数 dz_r/dt(t)
            t_eval: 输出时间点（如果为None则自动选择）
            x0: 初始状态（如果为None则默认全零）
            
        返回：
            sol: solve_ivp求解结果对象
                sol.t: 时间数组
                sol.y: 状态数组 [10 x N]
        """
        if x0 is None:
            x0 = np.zeros(10)  # 初始状态：静止
        
        # 调用scipy的ODE求解器
        sol = solve_ivp(
            fun=lambda t, x: self.equations_of_motion(t, x, z_r_func, dz_r_dt_func),
            t_span=t_span,
            y0=x0,
            t_eval=t_eval,
            method='RK45',  # 龙格-库塔法
            rtol=1e-6,
            atol=1e-9
        )
        
        return sol
    
    def extract_pelvis_acceleration(self, sol, z_r_func, dz_r_dt_func):
        """
        提取骨盆加速度（用于舒适性评价）
        
        参数：
            sol: solve_ivp求解结果
            z_r_func: 路面激励函数
            dz_r_dt_func: 路面速度函数
            
        返回：
            t: 时间数组
            a_p: 骨盆加速度数组 [m/s²]
        """
        t = sol.t
        x = sol.y  # [10 x N]
        
        # 提取位移和速度
        z_s = x[2, :]  # 座椅位移
        z_p = x[3, :]  # 骨盆位移
        z_h = x[4, :]  # 头位移
        v_s = x[7, :]  # 座椅速度
        v_p = x[8, :]  # 骨盆速度
        v_h = x[9, :]  # 头速度
        
        # 用动力学方程计算骨盆加速度（比差分法更精确）
        a_p = np.zeros_like(t)
        for i in range(len(t)):
            a_p[i] = (1.0 / self.m_p) * (
                self.k_p * (z_s[i] - z_p[i]) + self.c_p * (v_s[i] - v_p[i])
                - self.k_h * (z_p[i] - z_h[i]) - self.c_h * (v_p[i] - v_h[i])
            )
        
        return t, a_p


# 快速测试代码
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    
    # 创建模型
    model = Vehicle5DOF()
    
    # 模拟简单正弦路面
    t_test = np.linspace(0, 10, 1000)
    z_r_test = 0.01 * np.sin(2 * np.pi * 2 * t_test)  # 频率2Hz，幅值1cm
    dz_r_dt_test = np.gradient(z_r_test, t_test[1] - t_test[0])
    
    # 创建插值函数
    z_r_func = interp1d(t_test, z_r_test, kind='linear', fill_value='extrapolate')
    dz_r_dt_func = interp1d(t_test, dz_r_dt_test, kind='linear', fill_value='extrapolate')
    
    # 仿真
    print('开始仿真...')
    sol = model.simulate([0, 10], z_r_func, dz_r_dt_func, t_eval=t_test)
    
    # 提取骨盆加速度
    t, a_p = model.extract_pelvis_acceleration(sol, z_r_func, dz_r_dt_func)
    
    # 绘图
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    
    # 路面激励
    axes[0].plot(t, z_r_test * 1000)
    axes[0].set_ylabel('路面高程 [mm]')
    axes[0].set_title('输入：路面激励')
    axes[0].grid(True)
    
    # 位移响应
    axes[1].plot(t, sol.y[3, :] * 1000, label='骨盆位移')
    axes[1].plot(t, sol.y[4, :] * 1000, label='头部位移', alpha=0.7)
    axes[1].set_ylabel('位移 [mm]')
    axes[1].set_title('响应：位移')
    axes[1].legend()
    axes[1].grid(True)
    
    # 骨盆加速度
    axes[2].plot(t, a_p)
    axes[2].set_xlabel('时间 [s]')
    axes[2].set_ylabel('加速度 [m/s²]')
    axes[2].set_title('输出：骨盆加速度（舒适性评价点）')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print(f'骨盆加速度RMS: {np.std(a_p):.4f} m/s²')
