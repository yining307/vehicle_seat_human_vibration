# 汽车-座椅-人体5DOF垂向振动与乘坐舒适性分析

## 项目简介
本项目实现了一个5自由度（5DOF）的四分之一车-座椅-人体垂向振动模型，用于评估汽车乘坐舒适性。

### 三大创新点
1. **ISO 8608随机路面 + 车速映射**：基于ISO 8608标准生成不同等级路面激励，通过车速映射到时间域
2. **骨盆加速度评价**：选用人体骨盆（下躯干）加速度作为舒适性评价点，更符合人体感受
3. **Monte Carlo不确定性分析**：考虑人体参数个体差异，进行统计分析

### 技术路线
```
ISO 8608路面生成 → 5DOF动力学仿真 → 骨盆加速度提取 → ISO 2631 Wk加权 → 舒适性指标(a_w,rms, VDV) → Monte Carlo统计
```

## 项目结构
```
car_vib/
├── src/                   
│   ├── road/              # 路面激励模块
│   │   └── iso8608.py     # ISO 8608随机路面生成
│   ├── model/             # 车辆-人体模型
│   │   └── vehicle_5dof.py # 5DOF垂向振动模型
│   ├── comfort/           # 舒适性评价模块
│   │   └── iso2631.py     # ISO 2631加权滤波器
│   └── analysis/          # 分析工具
│       └── monte_carlo.py # Monte Carlo仿真
├── scripts/               
│   ├── run_single.py      # 单次仿真
│   └── run_monte_carlo.py # 批量Monte Carlo仿真
├── results/               # 仿真结果输出目录
├── requirements.txt       # Python依赖包
└── README.md             # 项目说明
```

## 环境配置
```bash
pip install -r requirements.txt
```

## 快速开始

### 单次仿真
```bash
python scripts/run_single.py
```

### Monte Carlo批量仿真
```bash
python scripts/run_monte_carlo.py
```

## 参数说明
- **路面等级**：A-H（A为最好路面，H为最差）
- **车速**：20-120 km/h
- **仿真时长**：默认60秒
- **采样频率**：500 Hz

## 输出结果
- 时域响应曲线（位移、速度、加速度）
- 频域PSD验证图
- 舒适性指标（a_w,rms, VDV）
- Monte Carlo统计分布图（箱线图、直方图、置信区间）

## 参考文献
- ISO 8608:2016 - Mechanical vibration - Road surface profiles
- ISO 2631-1:1997 - Mechanical vibration and shock - Evaluation of human exposure to whole-body vibration
