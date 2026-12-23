# BirotationRelativePose

独立复现 Hongbo Zhao 等人的 [A Birotation Solution for Relative Pose Problems，arXiv:2505.02025v1](https://arxiv.org/abs/2505.02025v1)。输入两幅图像的已标定匹配点，输出将参考相机坐标变换到目标相机坐标的旋转 $R$、单位平移方向 $t$ 和本质矩阵 $E$。

**已完成**三轴双旋转求解、两组合成鲁棒性扫描，以及 ScanNet 样例和 KITTI Odometry 04 的实测。原作者的[项目页](https://mias.group/birotation-solution/)在本次复现时未提供可下载的代码和自建数据。本文档中的数字均为本仓库实测，不能视为原文全套表格的验证。

[公式与实现差异](docs/method.md) · [完整实验命令](docs/experiments.md) · [数据与图表](results/)

## 运行第一个例子

使用 Python 3.10 或更新版本，在仓库根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m birotation examples/matches.csv examples/camera.json
python -m unittest discover -s tests -v
```

[示例匹配](examples/matches.csv)有 200 对观测，含 20% 高噪声匹配。使用本次实验环境，输出的旋转误差约 0.0251°，平移方向误差约 0.0589°。[相机文件](examples/camera.json)中的 `R_gt` 和 `t_gt` 仅用于核对，求解器不读取它们。

- CSV 无表头，每行按 `u1,v1,u2,v2` 排列，单位为像素，至少五对。输入前需校正镜头畸变。
- JSON 中 `K1` 必填。省略 `K2` 时共用内参。可同时给出 `R_init` 和非零 `t_init`，跳过本质矩阵初始化。
- 输出方向遵循 $X_2=R X_1+t$。单目两视图无法恢复平移长度。已知纯旋转时加 `--rotation-only`，此时只评估旋转，输出中的 `t` 和 `E` 为 `null`。极小视差下的平移方向也可能不可靠。
- `--preset general|stereo|vo` 设置轴权重，`--method five|eight|magsac` 选择初值，`--check-four` 枚举两组旋转和两个平移符号。用 `--axes X` 或 `--metric ratio` 分别进行单轴和比值残差消融。
- 输出 `fits` 保留每个可用轴的两个旋转矩阵、代价、内点数、迭代步数和停止原因。`limit` 表示达到 100 步上限。可以通过 Python 接口调整 `max_steps`。

### Python 接口

```python
import json
from pathlib import Path
import numpy as np
from birotation import estimate
from birotation.metrics import errors

data = np.loadtxt("examples/matches.csv", delimiter=",")
cam = json.loads(Path("examples/camera.json").read_text())
fit = estimate(data[:, :2], data[:, 2:], cam["K1"], cam.get("K2"))
print(fit.R, fit.t, fit.E)
print(fit.axis, fit.best.steps, fit.best.stop, fit.best.mask.sum())
print(errors(fit.R, fit.t, np.array(cam["R_gt"]), np.array(cam["t_gt"])))
```

## 算法

1. 用两组内参分别校正像素。默认从 OpenCV 五点 RANSAC 初始化相对位姿。
2. 按式 (37)–(41) 构造三组 $R_1,R_2$。对每组分别计算式 (34) 的角残差和式 (44)–(46) 的解析左扰动雅可比。
3. 每轮按上四分位筛选观测，解式 (47) 的六维阻尼方程，再按式 (48) 左乘旋转增量。
4. 选择 $\beta_i\hat d_i$ 最小的轴，恢复 $R=R_2^\top R_1$。按式 (50) 和正深度判据确定平移符号，构造 $E=[t]_\times R$。

论文没有完全指定叉积归一化、四分位阈值、变化率定义、符号投票等细节。式 (36) 的正则项与式 (47) 的更新也有区别，代码遵循式 (47)。见[逐式说明与数学检验](docs/method.md)。

## 复现结果

### 合成实验

图 7 对应的两组扫描共 **13,200 对**。另有 1,500 对纯旋转点集与 900 对轴向消融场景。五点初值与双旋转使用相同输入和初值，不使用真值进行优化。表中为每档 100 对样本的算术均值，平移误差保留方向正负。

| 条件 | 五点旋转误差 | 双旋转旋转误差 | 五点方向误差 | 双旋转方向误差 |
|---|---:|---:|---:|---:|
| σ = 0.5 px | 0.433° | 0.153° | 2.470° | 1.017° |
| σ = 1.0 px | 0.632° | 0.410° | 3.433° | 2.786° |
| σ = 2.0 px | 1.005° | 0.981° | 5.181° | 6.157° |
| 异常点 20% | 0.250° | 0.022° | 1.284° | 0.122° |
| 异常点 30% | 0.203° | 0.073° | 1.027° | 0.453° |

![两组扫描中五点初值与双旋转的平均旋转、平移方向误差](results/robustness.svg)

[完整汇总](results/synthetic.csv)显示，低噪声时双旋转通常改善初值。高噪声时，方向估计可能变差。轴向合成消融中，单轴与三轴 AUC 接近，没有重现表 V 中的显著差距。同初值下三个角差在模 π 意义下仅差符号，见[几何解释](docs/method.md#为什么单轴消融可能接近)。最终入选轴达到迭代上限的次数为噪声组 24、异常点组 1、纯旋转组 461、轴向组 1。所有结果均保留在统计中。

### ScanNet 公开样例

仅运行带真值的 15 对公开样例。以旋转与有向平移角误差的较大者计算 AUC，单位为百分数，越大越好。样本量很小，个别错误初始化会显著影响结果。

| 匹配 | 方法 | AUC@1° | @3° | @5° | @10° |
|---|---|---:|---:|---:|---:|
| LoFTR | 五点 | 0.00 | 4.01 | 7.65 | 10.49 |
| LoFTR | 五点 + 双旋转 | 0.00 | 9.25 | 10.89 | 18.29 |
| SIFT + LightGlue | 五点 | 0.00 | 0.00 | 6.77 | 15.49 |
| SIFT + LightGlue | 五点 + 双旋转 | 0.00 | 4.81 | 10.47 | 15.24 |

[逐对误差](results/scannet_pairs.csv) · [八点、MAGSAC 和比值残差对照](results/scannet.csv)

### KITTI Odometry 04

在 271 帧灰度图上，分别使用两种匹配器评测 270 个单目相邻帧对。单目每步采用单位平移，整段仅做一次 Sim(3) 对齐。帧间角误差下降，ATE 变化很小。

| 匹配 | 方法 | 平均旋转误差 | 平均方向误差 | ATE (m) | 旋转漂移 (°/100 m) | 平移漂移 (%) |
|---|---|---:|---:|---:|---:|---:|
| LoFTR | 五点 | 0.122° | 1.595° | 3.923 | 1.251 | 4.435 |
| LoFTR | 双旋转 | 0.057° | 0.824° | 3.888 | 0.957 | 4.282 |
| SIFT + LightGlue | 五点 | 0.100° | 1.245° | 3.840 | 0.775 | 4.121 |
| SIFT + LightGlue | 双旋转 | 0.043° | 0.639° | 3.848 | 0.569 | 4.096 |

![KITTI 04 对齐后位置误差曲线](results/trajectory.svg)

[LoFTR 轨迹与逐帧误差](results/kitti04/loftr-vo/) · [SIFT + LightGlue 轨迹与逐帧误差](results/kitti04/lightglue-vo/)

还进行了两项补充验证。

- **双目外参**使用 271 对整流图像。AUC@10° 从 53.76% 提升至 87.30%（[LoFTR](results/kitti04/loftr-stereo/summary.csv)），从 51.03% 提升至 83.83%（[SIFT + LightGlue](results/kitti04/lightglue-stereo/summary.csv)）。分量误差中的毫米值用标定基线长度换算。
- **纯旋转**从 28 张图各生成三种角度范围的目标图，分别比较五点、双旋转与单应法。上界为 15° 时，双旋转平均旋转误差为 0.101°（[LoFTR](results/kitti04/loftr-rotation/summary.csv)）和 0.027°（[SIFT + LightGlue](results/kitti04/lightglue-rotation/summary.csv)）。两条路径分别有 43/84 和 38/84 的入选轴达到迭代上限。

## 复现范围

上述实验覆盖论文的核心算法与若干评测流程。合成点云和运动分布包含自行选取的参数。纯旋转与双目外参采用 KITTI 04 构造的替代实验。尚未跑完整 ScanNet 1,500 对、YFCC100M 4,000 对、其余 KITTI 序列、作者自建数据或全部第三方对照方法。不能由这些结果推断论文报告的总体排名。

[运行指南](docs/experiments.md)列出了依赖版本、输入路径、数据来源、随机种子、指标定义及各实验命令。
