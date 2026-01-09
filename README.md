# NaVid-VLN-CE-Dagger 专家数据采集系统

本仓库基于 [NaVid](https://github.com/Navid-VLN/NaVid) 项目进行深度定制，旨在利用 **DAgger (Dataset Aggregation)** 框架在大规模连续环境（VLN-CE）中生成高质量的专家导航轨迹。

通过本项目，用户可以针对 RxR (Recursive x Room) 数据集生成“图像-文本指令-专家动作”三位一体的配对数据，为多模态具身大模型的微调提供教科书级的训练素材。



## 🛠 修改核心组件说明

本项目在原版 NaVid 基础上新增或修改了以下关键文件：

* **`run_dagger.py`**: 整个采集任务的驱动入口，负责初始化 Habitat 仿真环境与专家策略加载。
* **`VLN_CE/vlnce_baselines/dagger_trainer.py`**: 核心逻辑控制器。通过拦截 `shortest_path_sensor` 的输出，实现 100% 专家引导的数据抓取，并处理图像渲染与 LMDB 序列化。
* **`dagger_navid_vlnce.sh`**: 自动化启动脚本。集成了针对 **RTX 5090 / CUDA 12.8** 环境的 EGL 渲染补丁及动态参数覆盖逻辑。
* **配置文件**:
    * `navid_rxr_dagger.yaml`: 控制 DAgger 的混合概率 $p$、采集总量 `update_size` 等策略参数。
    * `dagger_task_navid_rxr.yaml`: 定义底层物理步长（0.25m）、转向角度（30°）及传感器配置。

## 📊 专家数据集生成原理

系统遵循 DAgger 的控制权分配逻辑：
$$\pi_{active} = \beta \cdot \pi^* + (1-\beta) \cdot \hat{\pi}$$

在当前配置下（`p: 1.0`），$\beta$ 恒等于 1。系统完全由仿真器内部的 **ShortestPathSensor** 指导，记录 Agent 从起点到终点的每一帧视角及其对应的最优动作。



### 数据产出规格
* **存储格式**: LMDB (用于高速训练读取) + JPG (用于可视化验证)。
* **数据规模**: 经测试，完整采集后规模可达 **138GB+**。
* **配对内容**: `<第一视角图像, 导航文本指令, 专家下一步动作, 当前导航指标>`。

## 🚀 快速开始

### 1. 环境准备
与navid项目环境相同，下面是核心库，用于验证

habitat-lab / sim,0.3.3 / 0.1.7: 仿真核心,提供 3D 仿真环境和物理引擎，0.1.7 是目前适配该项目的稳定版本。
torch,2.7.1+cu128: 深度学习,支持 RTX 5090 和 CUDA 12.8 的高性能版本。
bitsandbytes,0.48.2,5090: 显存优化, 实现 4-bit/8-bit 量化，若缺失将导致 7B 模型撑爆显存。
transformers,4.31.0: 大模型框架,负责加载 NaVid 的视觉-语言底座模型（LLM）及 Tokenizer。
lmdb / msgpack,1.7.5 / 1.1.2: 数据存储,数据采集关键。DAgger 生成的 138G 专家轨迹通过此格式高速存取。
yacs / omegaconf,0.1.8 / 2.3.0: 配置管理,负责解析 .yaml 格式的任务与 DAgger 配置文件。
opencv-python,4.11.0.86: 图形处理,负责 dagger_trainer.py 中图像帧的捕捉、处理与 JPG 验证图保存。
```
### 2. 启动数据采集
```bash
bash dagger_navid_vlnce.sh
```
### 3. 关键参数调优
如果需要修改采集行为，请编辑 dagger_navid_vlnce.sh 末尾的命令行参数：

IL.DAGGER.p 1.0: 1.0 表示纯专家数据，<1.0 可引入 Agent 试错逻辑。

IL.DAGGER.update_size 100: 设置本次运行采集的 Episode 总数。

## 项目结构树

```bash
--NaVid-VLN-CE
    --data                      # 生成的 138GB LMDB 数据存放路径 (已加入 .gitignore)
    --navid                     # 模型权重与核心推理逻辑
    --VLN_CE
        --vlnce_baselines
            dagger_trainer.py   # [重点] 专家动作拦截与存储逻辑
            --config/rxr_baselines
                navid_rxr_dagger.yaml  # [重点] DAgger 混合概率配置
        --habitat_extensions
            --config
                dagger_task_navid_rxr.yaml # [重点] 物理步长与传感器定义
    dagger_navid_vlnce.sh       # [重点] 自动化执行与 GPU 补丁脚本
    run_dagger.py               # 采集任务驱动入口
```
## 注意事项

* **磁盘预警**: 采集程序对磁盘空间需求极大。请确保 /dev/nvme 分区有至少 200GB 以上的剩余空间（建议使用 df -h 监控）。 
* **路径依赖**: dagger_task_navid_rxr.yaml 中的 GT_PATH 需修改为服务器上的绝对路径，否则 NDTW 指标计算会报错。




# NaVid-VLN-CE: DAgger 专家数据采集系统

本仓库基于 [NaVid](https://github.com/Navid-VLN/NaVid) 项目进行深度定制，旨在利用 **DAgger (Dataset Aggregation)** 框架在大规模连续环境（VLN-CE）中生成高质量的专家导航轨迹。通过本项目，用户可以针对 RxR 数据集生成“图像-文本指令-专家动作”对数据，为多模态具身大模型的微调提供素材。

---

## 🛠 修改核心组件说明

本项目在原版 NaVid 基础上新增或修改了以下关键文件，实现了专家数据的自动化采集：

* **`run_dagger.py`**: 任务驱动入口，负责初始化 Habitat 仿真环境与专家策略加载。
* **`VLN_CE/vlnce_baselines/dagger_trainer.py`**: 核心逻辑控制器，实现 100% 专家引导的数据抓取，并处理图像渲染与 LMDB 序列化。
* **`dagger_navid_vlnce.sh`**: 自动化启动脚本，集成了针对 **RTX 5090 / CUDA 12.8** 环境的 EGL 渲染补丁。
* **配置文件**:
    * `navid_rxr_dagger.yaml`: 控制 DAgger 概率 $p$、采集总量 `update_size` 等策略参数。
    * `dagger_task_navid_rxr.yaml`: 定义物理步长（0.25m）、转向角度（30°）及传感器配置。

---

## 📊 专家数据集生成效果

系统在执行过程中，通过 `ShortestPathSensor` 实时计算最优路径。



* **数据规模**: 经测试，完整采集后规模可达 **138GB**。
* **存储格式**: LMDB (用于高速训练读取) + JPG (用于可视化验证)。
* **数据内容**: 每一帧均包含 `<第一视角图像, 导航文本指令, 专家最优动作>`。

---

## ⚙️ 环境配置要求

可能会遇到环境配置等问题，NaVid-VLN-CE 需要的环境配置如下：

### 支持 NaVid-7B (RTX 5090/CUDA 12.8) 的核心环境配置：
* **操作系统**：Linux (推荐 Debian 12 / Ubuntu 22.04)
* **显卡**：NVIDIA RTX 5090 (24GB+)
* **python** == 3.9.24
* **cuda-toolkit** == 12.8.0
* **torch** == 2.7.1+cu128
* **torchvision** == 0.22.1+cu128
* **habitat-sim** == 0.1.7 (Stable for VLN-CE)
* **habitat-lab** == 0.3.3
* **transformers** == 4.31.0
* **bitsandbytes** == 0.48.2 (必须，用于 4-bit 量化加速)
* **peft** == 0.4.0 (用于 Adapter/LoRA 适配)
* **accelerate** == 0.21.0



### 支持 DAgger 专家轨迹采集与数据处理的环境配置：
* **lmdb** == 1.7.5 (核心存储，用于管理 138GB 轨迹数据)
* **msgpack** == 1.1.2
* **msgpack-numpy** == 0.4.8 (用于高效序列化观察值)
* **gym** == 0.21.0 (必须，切勿升级到 gymnasium)
* **opencv-python** == 4.11.0.86 (用于渲染与 JPG 验证图输出)
* **numpy** == 1.26.4
* **yacs** == 0.1.8
* **omegaconf** == 2.3.0
* **tqdm** == 4.67.1
* **imageio-ffmpeg** == 0.6.0
* **moviepy** == 2.2.1

---

## 📂 项目结构

```text
--NaVid-VLN-CE
    --data                      # 生成的 138GB LMDB 数据存放路径 (建议加入 .gitignore)
    --navid                     # 模型权重与核心推理逻辑
    --VLN_CE
        --vlnce_baselines
            dagger_trainer.py   # [修改] 专家动作拦截与存储逻辑
            --config/rxr_baselines
                navid_rxr_dagger.yaml  # [修改] DAgger 迭代与概率配置
        --habitat_extensions
            --config
                dagger_task_navid_rxr.yaml # [修改] 物理步长与传感器定义
    dagger_navid_vlnce.sh       # [新增] 自动化执行与 GPU 补丁脚本
    run_dagger.py               # [新增] 采集任务驱动入口


