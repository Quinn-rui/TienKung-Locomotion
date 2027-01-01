# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
"""TK3 V2 Walk config — 23-joint deploy-compatible version.

Matches the official ONNX model interface (Deploy_Tienkung/policy/walk_amp/policy.onnx):
  - 23 actions (excludes elbow_yaw×2, wrist_pitch×2, wrist_roll×2, head×2)
  - 84D per-step actor obs = ang_vel(3) + gravity(3) + cmd(3) + q(23) + dq(23) + action(23) + gait(6)
  - 10-frame history → 840D total actor input
  - Default joint angles and joint ordering match walk_amp.yaml
  - AMP-PPO, 10000 iters target
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
    RslRlSymmetryCfg,
)

import legged_lab.mdp as mdp
from legged_lab.assets.tienkung3 import TIENKUNG3_CFG
from legged_lab.envs.base.base_config import (
    BaseSceneCfg,
    CommandRangesCfg,
    CommandsCfg,
    DeployJointCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    RobotCfg,
    SimCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG

# ---------------------------------------------------------------------------
# 23-joint deployment mapping
# ---------------------------------------------------------------------------
# Isaac Lab joint order (31):
#   0:hip_pitch_l   1:hip_roll_l   2:hip_yaw_l    3:knee_l      4:ankle_pitch_l  5:ankle_roll_l
#   6:hip_pitch_r   7:hip_roll_r   8:hip_yaw_r    9:knee_r     10:ankle_pitch_r 11:ankle_roll_r
#  12:waist_yaw    13:waist_roll  14:waist_pitch 15:head_yaw   16:head_pitch
#  17:shoulder_pitch_l  18:shoulder_roll_l  19:shoulder_yaw_l  20:elbow_l      21:elbow_yaw_l  22:wrist_pitch_l  23:wrist_roll_l
#  24:shoulder_pitch_r  25:shoulder_roll_r  26:shoulder_yaw_r  27:elbow_r      28:elbow_yaw_r  29:wrist_pitch_r  30:wrist_roll_r
#
# Official ONNX output order (walk_amp.yaml joint_names, 23):
#   0:hip_pitch_l  1:hip_pitch_r  2:waist_yaw
#   3:hip_roll_l   4:hip_roll_r   5:waist_roll
#   6:hip_yaw_l    7:hip_yaw_r    8:waist_pitch
#   9:knee_l      10:knee_r
#  11:shoulder_pitch_l  12:shoulder_pitch_r
#  13:ankle_pitch_l     14:ankle_pitch_r
#  15:shoulder_roll_l   16:shoulder_roll_r
#  17:ankle_roll_l      18:ankle_roll_r
#  19:shoulder_yaw_l    20:shoulder_yaw_r
#  21:elbow_l           22:elbow_r

# 23 Isaac Lab joint indices that ARE controlled (excludes head, elbow_yaw, wrist_pitch, wrist_roll)
DEPLOY_JOINT_IDS = [
    0, 1, 2, 3, 4, 5,     # left leg
    6, 7, 8, 9, 10, 11,   # right leg
    12, 13, 14,            # waist
    17, 18, 19, 20,        # left arm (no elbow_yaw/wrist)
    24, 25, 26, 27,        # right arm (no elbow_yaw/wrist)
]

# Permutation: selected lab order → deploy observation order
DEPLOY_OBS_REORDER = [
    0, 6, 12,               # hip_pitch_l, hip_pitch_r, waist_yaw
    1, 7, 13,               # hip_roll_l, hip_roll_r, waist_roll
    2, 8, 14,               # hip_yaw_l, hip_yaw_r, waist_pitch
    3, 9,                   # knee_l, knee_r
    15, 19,                 # shoulder_pitch_l, shoulder_pitch_r
    4, 10,                  # ankle_pitch_l, ankle_pitch_r
    16, 20,                 # shoulder_roll_l, shoulder_roll_r
    5, 11,                  # ankle_roll_l, ankle_roll_r
    17, 21,                 # shoulder_yaw_l, shoulder_yaw_r
    18, 22,                 # elbow_l, elbow_r
]

# Scatter: deploy action index → Isaac Lab joint index
DEPLOY_ACTION_TO_LAB = [
    0, 6, 12,               # hip_pitch_l, hip_pitch_r, waist_yaw
    1, 7, 13,               # hip_roll_l, hip_roll_r, waist_roll
    2, 8, 14,               # hip_yaw_l, hip_yaw_r, waist_pitch
    3, 9,                   # knee_l, knee_r
    17, 24,                 # shoulder_pitch_l, shoulder_pitch_r
    4, 10,                  # ankle_pitch_l, ankle_pitch_r
    18, 25,                 # shoulder_roll_l, shoulder_roll_r
    5, 11,                  # ankle_roll_l, ankle_roll_r
    19, 26,                 # shoulder_yaw_l, shoulder_yaw_r
    20, 27,                 # elbow_l, elbow_r
]

# Default joint positions for 31 joints in Isaac Lab order.
# The 23 deploy joints use official defaults; the 8 uncontrolled joints keep original defaults.
DEPLOY_DEFAULT_JOINT_POS_ISAAC = [
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,    # left leg (hip_pitch, roll, yaw, knee, ankle_pitch, ankle_roll)
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,    # right leg
    0.0, 0.0, 0.0,                         # waist
    0.0, 0.0,                               # head (uncontrolled, keep at 0)
    0.2, 0.1, 0.0, -0.5, 0.0, 0.0, 0.0,   # left arm (shoulder_pitch, roll, yaw, elbow, elbow_yaw*, wrist_pitch*, wrist_roll*)
    0.2, -0.1, 0.0, -0.5, 0.0, 0.0, 0.0,  # right arm (* = uncontrolled)
]

# Default positions for the 23 deploy joints, in deploy output order (matches walk_amp.yaml)
DEPLOY_DEFAULT_JOINT_POS_23 = [
    -0.15, -0.15, 0.0,      # hip_pitch_l, hip_pitch_r, waist_yaw
    0.0, 0.0, 0.0,           # hip_roll_l, hip_roll_r, waist_roll
    0.0, 0.0, 0.0,           # hip_yaw_l, hip_yaw_r, waist_pitch
    0.3, 0.3,                 # knee_l, knee_r
    0.2, 0.2,                 # shoulder_pitch_l, shoulder_pitch_r
    -0.15, -0.15,             # ankle_pitch_l, ankle_pitch_r
    0.1, -0.1,                # shoulder_roll_l, shoulder_roll_r
    0.0, 0.0,                 # ankle_roll_l, ankle_roll_r
    0.0, 0.0,                 # shoulder_yaw_l, shoulder_yaw_r
    -0.5, -0.5,               # elbow_l, elbow_r
]

# Verify mapping consistency
assert len(DEPLOY_JOINT_IDS) == 23, f"Expected 23 deploy joints, got {len(DEPLOY_JOINT_IDS)}"
assert len(DEPLOY_OBS_REORDER) == 23, f"Expected 23 obs reorder, got {len(DEPLOY_OBS_REORDER)}"
assert len(DEPLOY_ACTION_TO_LAB) == 23, f"Expected 23 action_to_lab, got {len(DEPLOY_ACTION_TO_LAB)}"
assert len(DEPLOY_DEFAULT_JOINT_POS_ISAAC) == 31, f"Expected 31 default pos, got {len(DEPLOY_DEFAULT_JOINT_POS_ISAAC)}"
assert len(DEPLOY_DEFAULT_JOINT_POS_23) == 23, f"Expected 23 default deploy pos, got {len(DEPLOY_DEFAULT_JOINT_POS_23)}"
# Check that all 23 deploy IDs are in valid range
for jid in DEPLOY_JOINT_IDS:
    assert 0 <= jid < 31, f"Deploy joint ID {jid} out of range [0, 30]"
# Check that action_to_lab points to valid deploy joint indices
for a2l in DEPLOY_ACTION_TO_LAB:
    assert a2l in DEPLOY_JOINT_IDS, f"action_to_lab target {a2l} not in deploy joints"
# Check bijection
assert sorted(DEPLOY_JOINT_IDS) == sorted(DEPLOY_ACTION_TO_LAB), "Deploy joints ≠ action targets!"


# ---------------------------------------------------------------------------
# Reward config (same structure as V2 walk, tuned for 23-joint)
# ---------------------------------------------------------------------------
@configclass
class GaitCfg:
    gait_air_ratio_l: float = 0.38
    gait_air_ratio_r: float = 0.38
    gait_phase_offset_l: float = 0.38
    gait_phase_offset_r: float = 0.88
    gait_cycle: float = 0.85


@configclass
class TK3V2DeployWalkRewardCfg:
    """Reward structure replicating the official walking policy behavior."""
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"std": 0.5})
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=mdp.energy, weight=-1e-3)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor", body_names=["knee_pitch.*", "shoulder_roll.*", "elbow_pitch.*", "pelvis"]
            ),
            "threshold": 1.0,
        },
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")}, weight=-2.0
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_roll.*"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "threshold": 500,
            "max_reward": 400,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["ankle_roll.*"]), "threshold": 0.2},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll.*"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "hip_yaw_.*_joint",
                    "hip_roll_.*_joint",
                    "shoulder_pitch_.*_joint",
                    "elbow_pitch_.*_joint",
                ],
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder_roll_.*_joint", "shoulder_yaw_.*_joint"])},
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "hip_pitch_.*_joint",
                    "knee_pitch_.*_joint",
                    "ankle_pitch_.*_joint",
                    "ankle_roll_.*_joint",
                ],
            )
        },
    )
    waist_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_.*_joint"])},
    )
    gait_feet_frc_perio = RewTerm(func=mdp.gait_feet_frc_perio, weight=1.0)
    gait_feet_spd_perio = RewTerm(func=mdp.gait_feet_spd_perio, weight=1.0)
    gait_feet_frc_support_perio = RewTerm(func=mdp.gait_feet_frc_support_perio, weight=0.6)
    ankle_torque = RewTerm(func=mdp.ankle_torque, weight=-0.0005)
    ankle_action = RewTerm(func=mdp.ankle_action, weight=-0.001)
    hip_roll_action = RewTerm(func=mdp.hip_roll_action, weight=-1.0)
    hip_yaw_action = RewTerm(func=mdp.hip_yaw_action, weight=-1.0)
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-2.0)


# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------
@configclass
class TienKung3V2DeployWalkFlatEnvCfg:
    amp_motion_files_display = ["legged_lab/envs/tienkung/datasets/motion_visualization/walk.txt"]
    device: str = "cuda:0"
    sim: SimCfg = SimCfg()
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=3.0,
        robot=TIENKUNG3_CFG,
        terrain_type="plane",
        terrain_generator=None,
        height_scanner=HeightScannerCfg(
            enable_height_scan=False,
            prim_body_name="pelvis",
            resolution=0.1,
            size=(1.6, 1.0),
            debug_vis=False,
            drift_range=(0.0, 0.0),
        ),
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=10,
        critic_obs_history_length=10,
        action_scale=0.25,
        terminate_contacts_body_names=["knee_pitch.*", "shoulder_roll.*", "elbow_pitch.*", "pelvis"],
        feet_body_names=["ankle_roll.*"],
        deploy_joint=DeployJointCfg(
            joint_ids=DEPLOY_JOINT_IDS,
            default_pos=DEPLOY_DEFAULT_JOINT_POS_23,
            obs_reorder=DEPLOY_OBS_REORDER,
            action_to_lab=DEPLOY_ACTION_TO_LAB,
        ),
    )
    reward = TK3V2DeployWalkRewardCfg()
    gait = GaitCfg()
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
        clip_actions=100.0,
        height_scan_offset=0.5,
    )
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=CommandRangesCfg(
            lin_vel_x=(-0.6, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.57, 1.57), heading=(-math.pi, math.pi)
        ),
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            lin_vel=0.2,
            ang_vel=0.2,
            projected_gravity=0.05,
            joint_pos=0.01,
            joint_vel=1.5,
            height_scan=0.1,
        ),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=EventCfg(
            physics_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "static_friction_range": (0.6, 1.0),
                    "dynamic_friction_range": (0.4, 0.8),
                    "restitution_range": (0.0, 0.005),
                    "num_buckets": 64,
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
                    "mass_distribution_params": (-5.0, 5.0),
                    "operation": "add",
                },
            ),
            reset_base=EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                    "velocity_range": {
                        "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                        "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
                    },
                },
            ),
            reset_robot_joints=EventTerm(
                func=mdp.reset_joints_by_scale,
                mode="reset",
                params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
            ),
            push_robot=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(10.0, 15.0),
                params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Agent config — 840→512→256→128→23
# ---------------------------------------------------------------------------
@configclass
class TienKung3V2DeployWalkAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 600  # 从9400续训到10000
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=None,
        rnd_cfg=None,
    )
    clip_actions = None
    save_interval = 100
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "tk3v2_deploy_walk"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "tk3v2_deploy_walk"
    wandb_project = "tk3v2_deploy_walk"
    resume = True
    load_run = ".*11-12-57"
    load_checkpoint = "model_9400.pt"
    load_optimizer = True

    # AMP parameters
    amp_reward_coef = 0.3
    amp_motion_files = ["legged_lab/envs/tienkung/datasets/motion_amp_expert/walk.txt"]
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.7
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 23  # 23 joints for deploy mode
