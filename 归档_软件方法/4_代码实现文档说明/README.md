# 翼面压力场重构软件 — 代码实现文档说明

## 一、项目概述

本软件实现了基于物理嵌入预测模型与隐空间数据同化的飞机翼面压力场重构方法，采用B/S四层架构，集成CFD仿真、多源预测、数据同化和数据交互与可视化功能。

- 平台地址：http://localhost:8000
- 运行环境：WSL2 (Ubuntu) + Python (conda cfdenv) + OpenFOAM 8
- 前端：原生HTML/CSS/JS单页应用
- 后端：FastAPI + Uvicorn
- 算法引擎：PyTorch、NumPy/SciPy、OpenFOAM

## 二、目录结构

```
1_软件源代码/
├── core/                        # 核心算法模块
│   ├── geometry/                # 翼型几何处理
│   │   ├── __init__.py          # AirfoilData类、load_airfoil()、close_trailing_edge()
│   │   └── cst.py               # CST参数化（Bernstein多项式，12参数）
│   ├── simulation/              # CFD仿真引擎
│   │   ├── meshing.py           # Gmsh网格生成（generate_geo, run_gmsh, msh_to_foam）
│   │   ├── build_case.py        # OpenFOAM算例构建（0/, constant/, system/）
│   │   └── run_solver.py        # simpleFoam求解器执行
│   ├── prediction/              # 快速预测模型
│   │   ├── panel.py             # Hess-Smith面板法
│   │   ├── deeponet.py          # DeepONet算子学习模型（R²=0.985）
│   │   ├── pgnnfoil.py          # PGNNfoil物理约束嵌入GNN（Ma=0.75跨音速）
│   │   └── neural.py            # sklearn MLP基线模型
│   ├── assimilation/            # 数据同化模块
│   │   ├── osse.py              # OSSE实验框架（合成观测生成）
│   │   ├── algorithms.py        # 3D-Var、EnKF、ETKF、LETKF、隐空间3D-Var
│   │   └── metrics.py           # RMSE、相关系数、评估函数
│   └── obs/                     # 观测数据管理
│       ├── models.py            # ObservationData数据模型
│       ├── validation.py        # 数据验证
│       └── storage.py           # 文件系统存储
├── webapp/                      # Web应用
│   ├── backend/
│   │   └── app.py               # FastAPI后端（全部API端点）
│   └── frontend/
│       └── index.html           # 单页前端应用（5个功能页面）
├── pipeline/
│   └── run_pipeline.py          # CLI命令行仿真流程
├── configs/                     # YAML工况配置文件
└── scripts/                     # 实验与训练脚本
    ├── batch_simulate.py        # 批量CFD仿真（141翼型）
    ├── train_surrogate_v2.py    # DeepONet训练脚本（最优模型）
    ├── train_surrogate_pinn.py  # PINN训练脚本
    ├── ablation_vae_da.py       # VAE-DA耦合消融实验
    ├── run_da_experiments.py    # OSSE数据同化实验
    ├── validate_model.py        # DeepONet vs CFD/实验验证
    ├── validate_da_windtunnel.py# 风洞数据同化验证
    └── mock_sensor.py           # 模拟传感器数据生成器

2_实验数据及说明/
├── 翼型数据库/                   # 152种UIUC Selig格式翼型坐标文件
├── 风洞实验数据/                 # Ladson (NACA 0012) + Pinkerton (NACA 4412)
├── CFD仿真结果/                  # 911个仿真案例索引
└── 训练模型/                     # 预训练模型权重文件
    ├── nn_surrogate_v2.pt       # DeepONet模型（R²=0.985, 911样本）
    ├── nn_surrogate_pinn.pt     # PINN模型（R²=0.45）
    └── nn_surrogate.pkl         # sklearn MLP基线（R²=0.35）

3_实验结果图/
├── 论文插图/                     # 直接用于论文的图表
├── 补充实验图/                   # 答辩修改补充图
├── 验证结果图/                   # 模型验证与DA实验图
└── 模型训练图/                   # 训练过程可视化

4_代码实现文档说明/
└── README.md                    # 本文件
```

## 三、核心模块说明

### 3.1 翼型几何处理 (core/geometry/)

- `load_airfoil(name)`: 从UIUC数据库加载翼型坐标，返回AirfoilData对象
- `AirfoilData.interpolate(n)`: 三次样条插值至n个点
- `close_trailing_edge(airfoil)`: 尾缘闭合处理
- `cst.airfoil_to_cst(x, y, order=5)`: 翼型坐标 → 12个CST参数
- `cst.cst_to_airfoil(params, n=100)`: CST参数 → 翼型坐标重构
- `cst.get_cst_features(airfoil)`: 提取41维增强物理特征向量

### 3.2 CFD仿真引擎 (core/simulation/)

自动化流程：翼型坐标 → Gmsh网格 → OpenFOAM算例 → simpleFoam求解 → Cp提取

- 网格参数：翼面lc=0.005，远场lc=1.0，域尺寸[-20,21]×[-20,20]
- 求解器：simpleFoam + Spalart-Allmaras湍流模型
- 收敛准则：残差1e-5，最大500迭代

### 3.3 快速预测模型 (core/prediction/)

| 模型 | 适用工况 | 推理耗时 | 精度 |
|------|---------|---------|------|
| DeepONet | 亚音速多翼型稳态 | 0.1秒 | R²=0.985 |
| PGNNfoil | 跨音速Ma=0.75非定常 | 3~15秒 | MSE=0.03 |
| Hess-Smith面板法 | 势流快速预估 | <0.1秒 | 定性 |

**DeepONet架构**：Branch网络编码41维翼型特征→128维隐向量，Trunk网络编码x坐标（含Fourier位置编码）→基函数，输出为两者点积。上下表面分别预测各100点（余弦间距采样）。

**PGNNfoil架构**：将FVM Rusanov通量格式嵌入GNN前向传播路径，消息传递网络学习通量残差，6层128维隐层。支持Fast/Rollout/Hybrid三种推理模式。

### 3.4 数据同化模块 (core/assimilation/)

| 算法 | 方法类型 | 平均RMSE改进率 |
|------|---------|---------------|
| 隐空间3D-Var | 变分（VAE隐空间） | 70.9% |
| 标准3D-Var | 变分 | 2.9% |
| ETKF | 集合 | 3.5% |
| LETKF | 局地集合 | 5.7% |

**隐空间3D-Var**：VAE编码器200→64→32→10维，解码器10→32→64→200维。在10维隐空间中通过L-BFGS-B优化器和PyTorch自动微分优化代价函数。

**OSSE框架**：从CFD"真值"生成合成观测，支持random/uniform/leading_edge等多种观测策略。

### 3.5 观测数据接口 (core/obs/)

- REST API: `POST /api/observations` 上传观测数据
- WebSocket: `WS /ws/observations` 实时流式接收传感器数据
- 存储路径: `data/observations/{airfoil}/{obs_id}/`

## 四、Web应用API接口

| 端点 | 方法 | 功能 |
|------|------|------|
| /api/airfoils | GET | 获取翼型列表 |
| /api/simulate | POST | 提交CFD仿真任务 |
| /api/predict | POST | 执行快速预测 |
| /api/compare | POST | 多模型对比预测 |
| /api/assimilate | POST | 执行数据同化 |
| /api/experiments | GET | 浏览风洞实验数据 |
| /api/observations | POST/GET | 上传/查询观测数据 |
| /api/jobs/{id} | GET | 查询任务状态 |
| /api/results | GET | 浏览历史结果 |
| /api/pgnnfoil/rollout | POST | PGNNfoil多步推演 |

## 五、环境配置与运行

### 依赖环境
- Python 3.8+ (Miniconda, cfdenv环境)
- OpenFOAM 8: /home/air/OpenFOAM/OpenFOAM-8/
- Gmsh 4.14: /usr/local/bin/gmsh
- 关键Python包: numpy, scipy, matplotlib, torch, fastapi, uvicorn, pydantic, scikit-learn

### 启动命令
```bash
conda activate cfdenv
cd /home/air/cfddata/webapp
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

### 批量仿真
```bash
conda activate cfdenv
cd /home/air/cfddata
python scripts/batch_simulate.py
```

### 运行DA实验
```bash
python scripts/run_da_experiments.py --airfoils naca0012,naca2412,rae2822
python scripts/ablation_vae_da.py  # VAE-DA消融实验
```

### 训练DeepONet
```bash
python scripts/train_surrogate_v2.py  # 输出模型至 models/nn_surrogate_v2.pt
```

## 六、实验数据说明

### 6.1 翼型数据库
- 来源：UIUC Airfoil Coordinates Database (m-selig.ae.illinois.edu)
- 格式：Selig格式坐标文件（.dat）
- 数量：152种，涵盖NACA 4/5/6位数、Eppler、Wortmann FX、RAE等系列
- 筛选标准：点数≥55、厚度8%~18%、弯度<6%

### 6.2 CFD仿真数据
- 求解器：OpenFOAM 8 simpleFoam
- 翼型数：141种（11种因网格/收敛问题排除）
- 总样本：911个（多翼型×多攻角）
- 工况范围：AoA=-2°~8°, Re=3×10⁶, Ma=0.5
- 存储路径：results/cfd/{airfoil}/{condition_id}/

### 6.3 风洞实验数据
- Ladson实验（NASA TM 100526）：NACA 0012, Re=3M, Ma=0.3, AoA=0°~8°
- Pinkerton实验（NACA TR-563）：NACA 4412, Re=3.1M, AoA=0°~8°

### 6.4 预训练模型
- nn_surrogate_v2.pt: DeepONet, 44100参数, 911样本训练, R²=0.985
- nn_surrogate_pinn.pt: PINN, 15→64→64→100, R²=0.45
- nn_surrogate.pkl: sklearn MLP基线, R²=0.35
