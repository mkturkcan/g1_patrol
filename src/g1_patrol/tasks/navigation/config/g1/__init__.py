"""Unitree G1 navigation tasks."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="G1Patrol-Navigate-Crowd",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.crowd_env_cfg:G1CrowdNavEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1CrowdNavPPORunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-NYC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nyc_env_cfg:G1NycNavEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycTeacherPPORunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-NYC-Lidar",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nyc_env_cfg:G1NycNavLidarStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycLidarDistillationRunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-NYC-Camera",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nyc_env_cfg:G1NycNavCameraStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycCameraDistillationRunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-Civic",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.civic_env_cfg:G1CivicNavEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1CivicTeacherPPORunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-Civic-Lidar",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.civic_env_cfg:G1CivicNavLidarStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1CivicLidarDistillationRunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-Civic-Camera",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.civic_env_cfg:G1CivicNavCameraStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1CivicCameraDistillationRunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-NYC-GameView",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gameview_env_cfg:G1NycGameViewEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycTeacherPPORunnerCfg",
    },
)

# Sidestep's non-privileged references: the students in the game view's world (``scripts/bench/run_policy.py``). The
# teacher's runner is registered as well, to check that these worlds play the game view's episodes.
gym.register(
    id="G1Patrol-Navigate-NYC-GameView-Lidar",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gameview_env_cfg:G1NycGameViewLidarEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycLidarDistillationRunnerCfg",
        "rsl_rl_teacher_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycTeacherPPORunnerCfg",
    },
)

gym.register(
    id="G1Patrol-Navigate-NYC-GameView-Camera",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gameview_env_cfg:G1NycGameViewCameraEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycCameraDistillationRunnerCfg",
        "rsl_rl_teacher_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1NycTeacherPPORunnerCfg",
    },
)
