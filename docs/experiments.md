# 从干净环境重跑

在仓库根目录执行以下 Bash 命令。基础求解器只依赖 NumPy 和 OpenCV。实验脚本从仓库根目录按模块运行。提供的结果采自 Debian 13、x86-64 CPU、Python 3.12.16，使用 NumPy 2.3.5、OpenCV 5.1.0、Matplotlib 3.10.8、PyTorch 2.9.1+cpu 与 Kornia 0.8.2。单元测试也在 NumPy 2.2.6、OpenCV 4.12.0 下通过。不同版本的随机采样与优化实现可能导致数值变化。

## 1. 核心、测试与合成数据

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]' numpy==2.3.5 opencv-python-headless==5.1.0.95 matplotlib==3.10.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.synthetic --quick --out runs/quick
python -m experiments.synthetic --jobs 6 --seed 250502025 --out runs/full
python -m experiments.plot runs/full/summary.csv --out runs/full
```

[合成脚本](../experiments/synthetic.py) 按实验、档位、试次生成独立随机流。完整实验输出逐对记录 `pairs.csv`、汇总 `summary.csv` 和绘图脚本输出的 `robustness.svg`。每对含 200 个共同可见点。

| 组别 | 取值 | 每档帧对 | 与论文的关系 |
|---|---|---:|---|
| noise | 0 至 2 px，每 0.02 px 一档 | 100 | §IV-B3 第一组，101 档 |
| outliers | 0 至 0.30，每 0.01 一档 | 100 | §IV-B3 第二组，31 档。正常与异常点的高斯标准差分别为 0.1 和 10 px |
| rotation | 旋转角上界 5°、10°、15° | 500 | 纯旋转点集补充测试，像素标准差 0.1 px |
| axis | 沿负 X、负 Y、负 Z 平移 0.5 | 300 | 与表 V 同类的合成消融，像素标准差 0.1 px |

补充的生成参数为 1280×960 像素，焦距 800 px，主点 (640,480)。首相机与世界系重合。均匀采样边长 4、中心 (0,0,6) 的立方体，投影后只保留两幅图中均可见的点，再对两端像素的两个分量独立加噪。除纯旋转组外，旋转角在 0 至 10° 均匀采样。旋转轴和一般运动的平移方向在球面均匀采样，平移长度在 0.3 至 0.8 均匀采样。异常点按比例无放回抽取，保留其匹配关系，仅增加扰动。原文没有给出全部场景参数、随机种子和逐点数据。

完整重跑应生成 15,600 个场景、34,800 条方法记录、288 条汇总记录。下面的 SHA-256 用于核对同一软件环境下的结果，跨平台复现可比较误差与分布。

| 文件 | SHA-256 |
|---|---|
| pairs.csv | `7ecb37a836261cd5bf9dd4b90be6b26adfe1ba9637c087e8cfc6d4caa06fa315` |
| summary.csv | `19f0f45b74ede79b2ef71619ed0e691398e64b48a1eb7ee670d8c32e742d9f8f` |

## 2. 真实图像匹配依赖

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[matching]'
```

[匹配模块](../experiments/matching.py) 首次运行会下载并校验 [LoFTR outdoor](https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt) 和 [SIFT LightGlue](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth) 所需权重。可通过 `--weights` 指向已有目录。稠密路径采用 MegaDepth 训练的 LoFTR outdoor。稀疏路径采用 OpenCV SIFT，特征数设置为 2048，对比度阈值为 0.01，使用 RootSIFT 描述子和以弧度表示的方向。图像按指定长边等比缩放后对宽高分别取 8 的倍数，将匹配坐标映回原始像素后再估计位姿。不同的输入分辨率会改变匹配数量、耗时和结果。数据与权重遵循各自的使用条款。

## 3. ScanNet 与 YFCC100M

```bash
git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git data/superglue
git -C data/superglue checkout ddcf11f42e7e0732a0c4607648f9448ea8d73590
a=data/superglue/assets
python -m experiments.pairs "$a/scannet_sample_pairs_with_gt.txt" "$a/scannet_sample_images" \
  --matcher both --size 640 --threads 4 --out runs/scannet
```

以上运行的是公开样例的全部 15 对。脚本读取 [SuperGlue 的位姿评测格式](https://github.com/magicleap/SuperGluePretrainedNetwork#test-set-pair-file-format-explained)，每行两个文件名、两个旋转标志、两个按行展开的内参矩阵与一个 4×4 真值变换。按样例代码的约定用 `np.rot90` 应用标志，并在匹配后反变换像素坐标。按五点 RANSAC、线性八点、MAGSAC 分别计算初值与双旋转结果，另用五点初值比较原始比值残差。

若本地已有对应的完整图像，可执行下列命令。仓库提供的完整配对列表只有路径和标定真值，样例目录不包含完整图像。

```bash
python -m experiments.pairs "$a/scannet_test_pairs_with_gt.txt" data/scannet --out runs/scannet-full
python -m experiments.pairs "$a/yfcc_test_pairs_with_gt.txt" data/yfcc100m --out runs/yfcc
```

## 4. KITTI 04

[下载脚本](../experiments/fetch_kitti04.py) 从[公开镜像的固定版本](https://huggingface.co/datasets/yujie2696/kitti_odometry_04/tree/3871e0e968649f4b70d5e4b0dee40a8c2990333b)取得 542 幅灰度图和标定文件，从 [KITTI 官方评测数据](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)取得轨迹，核验文件摘要。只需约 140 MiB 的原始数据空间。已有官方数据时，直接指定序列目录和真值路径即可，无须下载。

```bash
python -m experiments.fetch_kitti04
seq=data/kitti/sequences/04
gt=data/kitti/poses/04.txt
for m in loftr lightglue; do
  for task in vo stereo; do
    d=runs/kitti04/$m-$task
    python -m experiments.kitti_matches "$seq" --task "$task" --matcher "$m" \
      --size 384 --jobs 3 --out "$d"
    if [ "$task" = vo ]; then
      python -m experiments.kitti "$d" "$seq/calib.txt" --poses "$gt" --out "$d"
    else
      python -m experiments.kitti "$d" "$seq/calib.txt" --out "$d"
    fi
  done
  python -m experiments.rotation "$seq" --matcher "$m" --size 384 --stride 10 \
    --jobs 3 --out "runs/kitti04/$m-rotation"
done
python -m experiments.plot runs/full/summary.csv --kitti runs/kitti04 --poses "$gt" --out runs
```

- 匹配与估计分开，前者不读取真值。每个匹配文件按照参考帧编号命名，内容为 $N\times4$ 的像素坐标。相同输入和配置下加 `--resume` 可复用现有匹配。改变配置或序列时请使用新目录。内存有限时将 `--jobs` 调成 1。
- 单目 VO 用左目相邻帧，双目外参用同一时刻的左右目。VO 把每步单位平移与旋转组成参考到目标的变换，再将其逆变换右乘到相机到世界的位姿。真值仅参与评估。一次全局 Sim(3) 对齐无法恢复逐步变化的速度。若有任意一步失败，保留逐对结果并省略该方法的轨迹指标。
- 输出 `*_unit.txt` 和 `*_aligned.txt` 分别为单位步长、整体相似对齐后的轨迹，每行按 KITTI 格式保存相机到世界的 3×4 矩阵。ATE 是位置误差的均方根。分段误差每隔 10 帧取起点，按真值累计路程选取第一个超过 100、200、…、800 m 的终点，分别计算角度与平移偏差，并按标称段长归一化。
- 双目用整流后的 $P_0,P_1$ 推得相对姿态与基线。仅在输出分量误差时使用已知基线长度将方向还原成毫米。纯旋转按帧号 0、10、…、270 选 28 张左图，对每张图用 $KRK^{-1}$ 生成三个目标图。旋转轴均匀，角度均匀落在零到对应上界之间，边界填黑。单应基线使用 3 px RANSAC 阈值并投影回 SO(3)。

## 5. 误差与汇总

旋转误差为 SO(3) 测地角，平移误差为两条**有向**向量的夹角，反向计 180°。实现以稳定的 `atan2` 等价式计算。每对取两者较大值，纯旋转仅取旋转误差。AUC 按 SuperGlue 式排序召回曲线做梯形积分，在 1°、3°、5°、10° 截断并归一化为百分数。失败记为正无穷，留在 AUC 分母中。均值仅统计有有效估计的帧对。`failed` 统计无解，`limits` 统计最终选择的轴达到 100 步上限，后者保留最后一次迭代结果。两个计数不能合并理解为精度达标率。
