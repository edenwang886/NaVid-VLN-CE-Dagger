#!/bin/bash

# 配置生成专家数据的路径
CONFIG_PATH="VLN_CE/vlnce_baselines/config/rxr_baselines/navid_rxr_dagger.yaml"
TRAJ_OUTPUT_DIR="data/expert_data_collection"

mkdir -p $TRAJ_OUTPUT_DIR

# 路径配置
export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/VLN_CE

# 设置并行分块数 (双卡 = 2)
CHUNKS=2

# GPU 和渲染配置（关键：针对 RTX 5090 的补丁）
export CUDA_VISIBLE_DEVICES=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia

# 执行
python run_dagger.py \
    --run-type dagger \
    --exp-config $CONFIG_PATH \
    --model-name "navid" \
    --model-path "model_zoo/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split" \
    --result-path "tmp/expert_log" \
    --exp-save "data" \
    --split-num 1 \
    --split-id 0 \
    IL.DAGGER.p 1.0 \
    IL.DAGGER.update_size 100 \
    IL.DAGGER.lmdb_features_dir "$TRAJ_OUTPUT_DIR" \
    TASK_CONFIG.DATASET.SPLIT "train" \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID 0

echo "专家数据生成完毕"