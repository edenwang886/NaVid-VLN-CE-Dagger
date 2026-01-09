#!/usr/bin/env python3

import argparse
import os
import sys
import json
import cv2  # 新增：用于保存图像
import numpy as np
import time # 新增：用于耗时统计
from tqdm import tqdm

# 路径配置
cur_dir = os.path.dirname(os.path.abspath(__file__))
vlnce_path = os.path.join(cur_dir, "VLN_CE")
if vlnce_path not in sys.path:
    sys.path.insert(0, vlnce_path)

from habitat.datasets import make_dataset
from habitat import Env
from vlnce_baselines.config.default import get_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-config", type=str, required=True)
    parser.add_argument("--run-type", type=str, default="dagger")
    parser.add_argument("--exp-save", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--split-num", type=int, required=True)
    parser.add_argument("--split-id", type=int, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--result-path", type=str, required=True)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()
    run_expert_collection(**vars(args))

def run_expert_collection(exp_config, split_num, split_id, result_path, opts=None, **kwargs):
    print(">>> [DEBUG] 正在加载配置文件...")
    config = get_config(exp_config, opts)
    config.defrost()
    
    # 强制检查专家传感器
    if "SHORTEST_PATH_SENSOR" not in config.TASK_CONFIG.TASK.SENSORS:
        config.TASK_CONFIG.TASK.SENSORS.append("SHORTEST_PATH_SENSOR")
    config.freeze()

    print(">>> [DEBUG] 正在加载数据集...")
    dataset = make_dataset(
        id_dataset=config.TASK_CONFIG.DATASET.TYPE, 
        config=config.TASK_CONFIG.DATASET
    )
    dataset.episodes.sort(key=lambda ep: ep.episode_id)
    dataset_split = dataset.get_splits(split_num)[split_id]

    # 这里的初始化通常是停在 SceneGraph 的地方
    print(f"Log: Initializing Environment (Turn Angle: {config.TASK_CONFIG.SIMULATOR.TURN_ANGLE}°)...")
    print(">>> [DEBUG] 准备创建 Habitat Env (此步骤涉及 3D 场景加载，可能较慢)...")
    start_time = time.time()
    env = Env(config=config.TASK_CONFIG, dataset=dataset_split)
    print(f">>> [DEBUG] 环境初始化成功，耗时: {time.time() - start_time:.2f}s")

    # 结果保存根目录
    save_dir = config.IL.DAGGER.lmdb_features_dir
    os.makedirs(save_dir, exist_ok=True)

    num_episodes = len(env.episodes)
    print(f">>> [DEBUG] 共计 {num_episodes} 条轨迹待采集...")

    for i in range(num_episodes):
        # 记录重置时间，这是切换场景时最慢的一步
        reset_start = time.time()
        obs = env.reset()
        episode = env.current_episode
        ep_id = episode.episode_id
        print(f"\n>>> [DEBUG] 开始采集 Episode {i+1}/{num_episodes} (ID: {ep_id}), 重置耗时: {time.time() - reset_start:.2f}s")
        
        # 为每个 Episode 创建独立的图像文件夹
        ep_vis_dir = os.path.join(save_dir, f"ep_{ep_id}_images")
        os.makedirs(ep_vis_dir, exist_ok=True)

        data_to_save = {
            "episode_id": ep_id,
            "instruction": episode.instruction.instruction_text,
            "turn_angle": config.TASK_CONFIG.SIMULATOR.TURN_ANGLE,
            "steps": []
        }

        step_count = 0
        while not env.episode_over:
            # 获取专家动作
            best_action = env.task.sensor_suite.get_observations(
                observations=obs, episode=episode, task=env.task
            )["shortest_path_sensor"][0]

            # --- 保存图像 ---
            img_name = f"step_{step_count:04d}_act_{best_action}.jpg"
            if "rgb" in obs:
                img_bgr = cv2.cvtColor(obs["rgb"], cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(ep_vis_dir, img_name), img_bgr)
            
            # 记录步骤数据
            data_to_save["steps"].append({
                "step": step_count,
                "action": int(best_action),
                "image_path": img_name
            })

            obs = env.step(best_action)
            step_count += 1
            
            # 每 50 步打印一次，证明程序没死
            if step_count % 50 == 0:
                print(f"    - [DEBUG] Episode {ep_id} 已采集 {step_count} 步...")

        # 保存轨迹 JSON
        with open(os.path.join(save_dir, f"traj_{ep_id}.json"), "w") as f:
            json.dump(data_to_save, f, indent=4)
        print(f">>> [DEBUG] Episode {ep_id} 采集完成，共 {step_count} 步。")

    print(f"Log: Split {split_id} collection finished.")
    env.close()

if __name__ == "__main__":
    main()