"""The G1 on the New York tiles for an external controller that sees a color camera: the navigation environment of
the teacher (:class:`G1NycNavEnvCfg`, the same tiles, pedestrians and terminations) with a forward-looking color
camera on the head and the environment drawn as in the demo (``scripts/demo``: textured tiles, facades, sky; every
pedestrian an animated Isaac Sim character seen only by its own robot's camera; the capsules the simulation moves are
not drawn). Its actions are velocity commands for the walking policy in physical units (forward and lateral m/s, yaw
rate rad/s; ``squash="clamp"``), low-pass filtered as for the navigation policies. Used by
``scripts/bench/run.py`` (Sidestep, :mod:`g1_patrol.bench`), where foundation models drive the robots.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from ..b2w.camera_env_cfg import DemoLookCfg, spawn_hidden_pedestrian
from .nyc_env_cfg import (
    D435I_CFG,
    MID360_CFG,
    CameraStudentObservationsCfg,
    G1NycNavEnvCfg,
    LidarStudentObservationsCfg,
    NycSceneCfg,
    _pitch_quat,
)

HEAD_CAMERA_SIZE = (640, 360)
"""Width and height (pixels) of the head camera image."""
HEAD_CAMERA_HFOV = 90.0
"""Horizontal field of view (deg)."""
HEAD_CAMERA_PITCH = math.radians(12.0)
"""Downward pitch of the head camera: the D435i at this mount looks 47.6 deg down at the ground in front of the feet;
a game view looks ahead."""
HEAD_CAMERA_POS = (0.058, 0.018, 0.430)
"""The D435i's mount on torso_link (Unitree's g1_29dof_rev_1_0.urdf): about 1.2 m above the ground when standing."""


def head_rgb_cfg() -> TiledCameraCfg:
    aperture = 20.955
    width, height = HEAD_CAMERA_SIZE
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/head_rgb",
        offset=TiledCameraCfg.OffsetCfg(pos=HEAD_CAMERA_POS, rot=_pitch_quat(HEAD_CAMERA_PITCH), convention="world"),
        data_types=["rgb", "distance_to_image_plane"],  # (depth: the control of realistic transfers)
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=aperture / (2 * math.tan(math.radians(HEAD_CAMERA_HFOV) / 2)),
            horizontal_aperture=aperture,
            vertical_aperture=aperture * height / width,
            clipping_range=(0.05, 60.0),
        ),
        width=width,
        height=height,
    )


@configclass
class GameViewSceneCfg(NycSceneCfg):
    head_rgb = head_rgb_cfg()
    look = AssetBaseCfg(prim_path="/World/Demo", spawn=DemoLookCfg())
    """The demo's dressing (declared after the terrain, which it dresses)."""

    def __post_init__(self):
        self.sky_light = None  # the dressing has its own sky and sun
        for ped in self.pedestrians.rigid_objects.values():  # the camera sees the animated characters instead
            ped.spawn = ped.spawn.replace(func=spawn_hidden_pedestrian)


@configclass
class G1NycGameViewEnvCfg(G1NycNavEnvCfg):
    """The G1 navigation environment with a head color camera and the demo's look, commanded in physical units."""

    scene: GameViewSceneCfg = GameViewSceneCfg(num_envs=8, env_spacing=15.0)

    def __post_init__(self):
        super().__post_init__()
        self.actions.walker.squash = "clamp"  # the actions are the commands
        self.commands.nyc.debug_vis = False  # (goal markers would be drawn in every camera)
        self.commands.nyc.success_line = True  # the end of the block or the far side, as the tasks in words ask
        self.scene.head_rgb.update_period = 0.0


##
# Non-privileged references: the students in the same world, with their own head sensors.
##


@configclass
class GameViewStudentSceneCfg(GameViewSceneCfg):
    """The game view's world with the students' head sensors, which ray-cast the training meshes and the (hidden)
    pedestrian capsules as in training; the dressing is drawn for the color camera only."""

    mid360 = MID360_CFG
    d435i = D435I_CFG


@configclass
class G1NycGameViewLidarEnvCfg(G1NycGameViewEnvCfg):
    """Sidestep's episodes for the MID-360 lidar student (:class:`.nyc_env_cfg.G1NycNavLidarStudentEnvCfg`'s
    observations; the teacher's privileged state stays in the ``policy`` group)."""

    scene: GameViewStudentSceneCfg = GameViewStudentSceneCfg(num_envs=8, env_spacing=15.0)
    observations: LidarStudentObservationsCfg = LidarStudentObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.d435i = None
        self.scene.mid360.update_period = self.decimation * self.sim.dt


@configclass
class G1NycGameViewCameraEnvCfg(G1NycGameViewEnvCfg):
    """Sidestep's episodes for the D435i depth-camera student (:class:`.nyc_env_cfg.G1NycNavCameraStudentEnvCfg`'s
    observations)."""

    scene: GameViewStudentSceneCfg = GameViewStudentSceneCfg(num_envs=8, env_spacing=15.0)
    observations: CameraStudentObservationsCfg = CameraStudentObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.mid360 = None
        self.scene.d435i.update_period = self.decimation * self.sim.dt
