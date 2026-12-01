"""Run a pinned RoboWild ALOHA task on the isolated Lab 2 / Isaac Sim 4.5 port."""
import argparse
import json
import os
from pathlib import Path

def completed(stage):
    marker = os.environ.get("ROBOWILD45_RESULT_MARKER")
    if marker:
        Path(marker).write_text(stage + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("catalog", "prepare", "config", "reset", "step"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--task", default=os.environ.get("ROBOWILD_TASK", "01-01"))
    args = parser.parse_args()
    if args.stage == "catalog":
        from robowild.tasks import load_task
        task = load_task("robowild", args.task)
        data = {"task_id": task.task_id, "scene": str(task.scene), "instruction": task.instruction}
        print("PORT45", json.dumps(data), flush=True)
        completed(args.stage)
        return

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device=args.device, enable_cameras=True).app
    try:
        from runtime45 import install_runtime45
        install_runtime45()
        from robowild.tasks import load_task, make_env_cfg, make_env, prepare_task
        task = prepare_task(load_task("robowild", args.task))
        print("PORT45 prepare", task.evaluator_cls.__name__, flush=True)
        if args.stage == "prepare":
            completed(args.stage)
            return
        cfg = make_env_cfg(task, robot_type="Aloha", control_mode="joint_position", num_envs=1, device=args.device)
        cfg.rerender_on_reset = True
        cfg.recorders = None
        print("PORT45 config", {"dt": cfg.sim.dt, "decimation": cfg.decimation}, flush=True)
        if args.stage == "config":
            completed(args.stage)
            return
        env = make_env(task, cfg)
        try:
            obs, _ = env.reset(seed=0)
            print("PORT45 reset", {key: type(value).__name__ for key,value in obs.items()}, flush=True)
            if args.stage == "step":
                import torch
                action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
                obs, reward, terminated, truncated, _ = env.step(action)
                print("PORT45 step", {"reward": reward.tolist(), "terminated": terminated.tolist(),
                    "truncated": truncated.tolist(), "task_evaluation": {key: value.tolist() for key, value in env.evaluate().items()}}, flush=True)
        finally:
            env.close()
        completed(args.stage)
    except BaseException:
        import traceback
        traceback.print_exc()
        print("PORT45 ERROR", flush=True)
        raise
    finally:
        app.close()

if __name__ == "__main__":
    main()
