"""Play one trained Isaac-Lift-Franka policy on one physics backend and count successes.

Case study 08, Part 1, transfer evaluation. Protocol from ``PLAN.md``: each
final policy played on every backend, 1,024 environments, seed 7, 100
episodes, the task's success term as a rate with a 95 percent Wilson interval.

How the 100 episodes are chosen (fixed before any transfer run): all 1,024
environments run in play mode (the task's ``play_mode`` overrides, as Isaac
Lab's own play command applies them); the episodes counted are the first
complete episode of environments 0 to 99, so the sample does not favour short
episodes. The first episodes of all 1,024 environments are recorded too, as a
supplementary rate.

Success per episode is the task's ``success`` reward term's sticky flag (the
object reached the commanded pose with the gripper in contact at some step of
the episode), read just before the term resets it at the end of the episode.

Run inside the Isaac Lab environment, with the backend chosen by a preset
token, for example::

    python eval_transfer.py --task Isaac-Lift-Franka --checkpoint model.pt \\
        --num_envs 1024 --seed 7 --out result.json presets=ovphysx
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import time


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 percent Wilson score interval for a binomial rate (``(0, 0)`` when ``n`` is 0)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main(argv: list[str]) -> None:
    import argparse

    import torch

    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.envs import DirectMARLEnvCfg

    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.entrypoints.common import add_frontend_args, create_isaaclab_env, set_hydra_args
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train_label", default="", help="backend the policy was trained on, recorded in the output")
    add_launcher_args(parser)
    add_frontend_args(parser)
    args, remaining = setup_preset_cli(parser, argv)
    set_hydra_args(remaining)

    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=True)
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env_cfg.scene.num_envs = args.num_envs
        agent_cfg.seed = args.seed
        env_cfg.seed = args.seed
        env = create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=isinstance(env_cfg, DirectMARLEnvCfg))
        cleanup.callback(env.close)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        term = u.reward_manager.get_term_cfg("success").func
        n = u.num_envs
        first = torch.full((n,), -1, dtype=torch.int8, device=u.device)  # -1 not finished, else 0/1
        armed = {"on": False}
        original_reset = term.reset

        def recording_reset(env_ids=None):
            if armed["on"]:
                ids = torch.arange(n, device=u.device) if env_ids is None else torch.as_tensor(env_ids, device=u.device)
                fresh = ids[first[ids] < 0]
                first[fresh] = term.succeeded[fresh].to(torch.int8)
            original_reset(env_ids)

        term.reset = recording_reset

        obs = env.get_observations()
        armed["on"] = True
        max_steps = 3 * int(u.max_episode_length)
        steps = 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            while steps < max_steps and bool((first < 0).any()):
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                steps += 1
        wall = time.perf_counter() - t0

        f = first.cpu().tolist()
        sel = [x for x in f[: args.episodes] if x >= 0]
        allf = [x for x in f if x >= 0]
        s_sel, s_all = sum(sel), sum(allf)
        result = {
            "task": args.task,
            "checkpoint": args.checkpoint.rsplit("/", 1)[-1],
            "trained_on": args.train_label,
            "played_on_presets": remaining,
            "physics_cfg": type(getattr(env_cfg.sim, "physics", None)).__name__,
            "num_envs": n,
            "seed": args.seed,
            "steps_run": steps,
            "rollout_wall_s": wall,
            "episodes_counted": len(sel),
            "successes": s_sel,
            "success_rate": s_sel / len(sel) if sel else None,
            "wilson95": wilson_interval(s_sel, len(sel)),
            "all_envs_first_episodes": len(allf),
            "all_envs_successes": s_all,
            "all_envs_success_rate": s_all / len(allf) if allf else None,
            "all_envs_wilson95": wilson_interval(s_all, len(allf)),
        }
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1:])
