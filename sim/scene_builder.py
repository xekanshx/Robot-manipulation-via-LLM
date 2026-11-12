"""Shadow Hand scene: a fixed-base right Shadow Hand (vendored at
assets/shadow_hand/right_hand_scaled.xml, from real2sim/real2sim/07b_retarget --
MANO-tracked-hand-size-scaled copy of mujoco_menagerie's shadow_hand), plus a
knife and a cutting board, for the "hold the knife" skill (see sim/skills.py).

Standalone local policy sandbox (see demo.py for a runnable scene +
hold_knife()/chop() check) -- moved out of motiion-backend-main's
robot_planner into this own directory so new objects/skills/robot models can
be added here without touching the DB-backed robot-type registry /
agent_service / frontend, same relationship live_policy/ has to the so_arm100
path (but as its own top-level project rather than a module inside it).

Mounting choice: fixed base (no freejoint on rh_forearm -- see the vendored
XML's own comment), with only the two wrist joints (rh_WRJ1/rh_WRJ2) free.
rh_forearm's pos/quat are computed once here (place_hand_for_knife_grasp),
not hardcoded, from real2sim's own retargeted grasp data -- see that
function's docstring for why, and skills.hold_knife() for the contact-driven
finger-closing pass that corrects for how approximate that placement is.
"""
from pathlib import Path

import numpy as np
import mujoco

from sim.skills import add_grasp_weld

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets" / "shadow_hand"
HAND_XML_PATH = ASSETS_DIR / "right_hand_scaled.xml"

# Mesh `file` paths are resolved relative to the compiler's meshdir ("meshes",
# see the vendored XML) -- these two objects live one level up from there.
KNIFE_MESH_FILE = "../objects/knife/knife.obj"
BOARD_MESH_FILE = "../objects/board/board.obj"

# real2sim/real2sim/05_knife/knife_frame.json -- the real knife's handle/blade
# split in its own (scaled) local mesh frame: local Z is the blade axis, tip
# at -Z, butt/handle at +Z (same convention objects/knife/knife.obj was
# exported in -- see the conversion script's KNIFE_TARGET_LENGTH_M, which
# used this exact scale_applied value to confirm it's the same base asset).
KNIFE_HANDLE_LENGTH_M = 0.11161645798319328
KNIFE_BLADE_LENGTH_M = 0.1296835420168067
KNIFE_HALF_THICKNESS_M = 0.00695  # extent[1]/2 from the conversion script's reported board/knife extents

BOARD_HALF_THICKNESS_M = 0.0410  # extent[1]/2 from the conversion script's reported extent

# real2sim/real2sim/06b_align/canonical_grasp_result.json's "handle_mid_local"
# (also independently reproducible as (junction_z + butt_z)/2 from
# 05_knife/knife_frame.json -- 0.0651927 either way) -- the handle's
# midpoint in the knife's own local mesh frame.
KNIFE_HANDLE_MID_LOCAL = np.array([0.0, 0.0, 0.0651927404940203])

# A real chef's pinch/"choke-up" grip doesn't center the palm on the
# handle's midpoint (KNIFE_HANDLE_MID_LOCAL) the way a dagger/power grip
# does -- it chokes up close to the bolster, with thumb+index pinching the
# blade's flat sides right at the blade/handle junction and the remaining
# three fingers wrapping the handle behind that point. This anchor (used by
# place_hand_for_knife_grasp instead of the handle midpoint, and by
# skills.hold_knife() for which digits get the reduced "pinch" curl vs. full
# "wrap" curl) sits ~35% of the way from the junction toward the butt --
# junction_z (0.0094) + 0.35 * handle_length (0.1116), both from
# 05_knife/knife_frame.json -- i.e. just behind the bolster, not centered on
# the handle.
KNIFE_GRASP_ANCHOR_LOCAL = np.array([0.0, 0.0, 0.0094 + 0.3 * KNIFE_HANDLE_LENGTH_M])

# real2sim/real2sim/06b_align/canonical_grasp_result.json's "T_hand_knife_refined"
# ("kept": "refined") -- the rigid transform from the tracked human wrist frame
# to the knife at grasp time, fit from ~179 lift-phase frames of real video.
# Copied verbatim rather than re-derived at runtime, so this module has no
# dependency on the real2sim repo/venv at import time.
#
# Caveat, per that same result file (and why skills.hold_knife() does a
# contact-driven finger-closing pass on top of this instead of trusting it
# outright): refined_median_iou_chop is only 0.008 and
# refined_median_fingertip_dist_cm is 3.3cm -- this gets the hand into
# roughly the right neighborhood of the knife handle, not a precise grasp.
T_HAND_KNIFE_REFINED = np.array([
    [-0.44307103417020804, 0.6625044310980414, 0.6039668347308514, -0.1479923312907419],
    [0.6321446382920335, 0.7085876700416828, -0.31352299779048726, -0.029484369020612942],
    [-0.6356738274917231, 0.2428814374141434, -0.732753295728967, 0.02861437697640868],
    [0.0, 0.0, 0.0, 1.0],
])

# Knife resting pose on the board: local +Z (handle/butt) toward world +X
# (where the hand approaches from), local +Y (blade thickness/spine-to-edge's
# complementary thin axis) toward world +Z (up, i.e. lying flat on its side
# on the board -- the natural resting pose, not standing on its edge), local
# +X (spine-to-edge width) toward world +Y. This is a 90-degree-axis cyclic
# permutation, a valid rotation (det +1).
_KNIFE_WORLD_ROTATION = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])
BOARD_POS = np.array([0.0, 0.0, 0.0])
# Board.obj's own vertices are symmetric about its body origin (confirmed:
# bounds +-0.041 after BOARD_WORLD_ROTATION, matching BOARD_HALF_THICKNESS_M),
# so with BOARD_POS's z=0 the board's top surface is at +BOARD_HALF_THICKNESS_M,
# not +2*BOARD_HALF_THICKNESS_M (there's also no separate floor plane in this
# model at all -- right_hand_scaled.xml has none -- so a wrong height here
# isn't "resting a bit low/high", it's a multi-cm freefall before any contact).
# x=0.16 (not 0.0, i.e. not centered on the board): a knife handle lying
# directly on the board leaves zero clearance for fingers to get underneath
# it to wrap it -- confirmed directly (grid search over hand-placement
# params found literally 0 digits ever contacted the knife at x=0, across
# every anchor/thumb combination tried, vs. up to 4/5 once this overhang was
# introduced). A real knife handle overhanging the counter/board edge for
# exactly this reason is standard kitchen practice, not just a simulation
# workaround -- with the board spanning x in [-0.2, 0.2] (BOARD_WORLD_ROTATION
# keeps its long axis on world X), x=0.16 puts the butt (local z=0.121, i.e.
# world x=0.16+0.121=0.281) comfortably past the x=0.2 edge while the blade
# stays on/near the board.
KNIFE_POS = np.array([0.16, 0.0, BOARD_HALF_THICKNESS_M + KNIFE_HALF_THICKNESS_M])

# The board.obj conversion (convert_objects.py) scaled by extent[0] (the
# longest axis) without checking which axis is "up" -- extent[1] (0.082m,
# the thinnest axis) is the board's actual thickness, but at an identity
# quat that thin axis points along world Y (sideways), not world Z (up), so
# the board was standing on its edge rather than lying flat. This rotation
# (local Y -> world Z, local Z -> world -Y, local X -> world X unchanged)
# fixes that -- same cyclic-permutation-with-one-sign-flip construction as
# _PALM_WORLD_ROTATION above, for the same det=+1 reason.
BOARD_WORLD_ROTATION = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
])

# Target orientation for rh_palm (not rh_forearm -- composed with the
# forearm->palm rest transform below), chosen from this hand's own measured
# geometry rather than trusted from T_HAND_KNIFE_REFINED's rotation (see
# place_hand_for_knife_grasp's docstring for why that failed outright).
# Empirically probed (isolated single-finger full-curl test, forearm pinned
# at world identity): rh_ffdistal's position in rh_palm's own local frame
# went from rest (0.0279, 0.0, 0.1395) to fully curled (0.0283, -0.0415,
# 0.0661) -- i.e. this hand's fingers curl toward local -Y (and pull back
# toward the palm along -Z). That part was right and is kept (local Y ->
# world Z below preserves it). The 4 fingers' own knuckle positions are
# spread along local X (rh_ffknuckle at x=+0.0279 through rh_lfmetacarpal
# at x=-0.0279), so a cylindrical grip needs the grasped object's long axis
# along local X -- but an *earlier* version of this mapped local X -> world
# +X directly, which (since rh_thbase sits on the same, +x, side of the
# palm as rh_ffknuckle) put the thumb on the SAME side as the index finger
# along the knife's length, and that side landed toward the knife's BUTT,
# not the bolster -- i.e. a grip with the thumb wrapped in near the handle
# end, same silhouette as a power grip, no matter how the finger curl
# scales were tuned (confirmed directly: thumb always measured farther
# from the bolster than every other digit, by 0.01-0.08m, across a full
# grid search over thumb-base/spread/anchor params -- tuning curl amounts
# alone could never have fixed this, the hand was mirrored front-to-back).
# Flipping local X -> world -X (and local Z -> world +Y, to keep this a
# valid rotation) puts the thumb+index side toward the knife's bolster and
# the pinky side toward the butt instead -- confirmed via the same
# measurement: thumb now lands at local z=-0.027 (just past the bolster,
# onto the blade itself), index at +0.025, through pinky at +0.077 (deep on
# the handle toward the butt) -- which is the actual chef's pinch grip
# anatomy (thumb+index pinch near the bolster, other three wrap the handle
# behind them), matching a reference photo of a real chef's grip.
_PALM_WORLD_ROTATION = np.array([
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
])


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.reshape(-1))
    return quat


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def load_spec(xml_path: Path = HAND_XML_PATH) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(xml_path))


def add_knife(spec: mujoco.MjSpec, pos: np.ndarray, quat: np.ndarray) -> str:
    """Freejoint knife body (it's a graspable object, not scenery)."""
    spec.add_mesh(name="knife", file=KNIFE_MESH_FILE)
    body = spec.worldbody.add_body(name="knife", pos=list(pos), quat=list(quat))
    body.add_freejoint()
    body.add_geom(
        name="knife_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="knife",
        rgba=[0.82, 0.83, 0.86, 1.0],
        mass=0.12,
        friction=[1.0, 0.005, 0.0001],
    )
    return body.name


def add_board(spec: mujoco.MjSpec, pos: np.ndarray = BOARD_POS, quat: np.ndarray | None = None) -> str:
    """Static (no freejoint) cutting board -- scenery, not manipulated."""
    if quat is None:
        quat = _mat_to_quat(BOARD_WORLD_ROTATION)
    spec.add_mesh(name="board", file=BOARD_MESH_FILE)
    body = spec.worldbody.add_body(name="board", pos=list(pos), quat=list(quat))
    body.add_geom(
        name="board_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="board",
        rgba=[0.76, 0.58, 0.34, 1.0],
    )
    return body.name


def _rest_pose_transforms() -> tuple[np.ndarray, np.ndarray]:
    """(T_forearm_wrist, T_forearm_graspsite) at the wrist joints' zero pose,
    read via forward kinematics (not hand-derived from the XML's nested
    pos/quat chain -- direct FK is less error-prone than re-deriving that
    composition by hand).

    Builds a throwaway copy of the hand model with rh_forearm pinned at the
    world origin/identity purely to make this reading trivial; unrelated to
    the real scene's rh_forearm placement, which is computed from these
    results in place_hand_for_knife_grasp().
    """
    spec = load_spec()
    forearm = spec.body("rh_forearm")
    forearm.pos = [0.0, 0.0, 0.0]
    forearm.quat = [1.0, 0.0, 0.0, 0.0]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    wrist_id = model.body("rh_wrist").id
    t_wrist = np.eye(4)
    t_wrist[:3, :3] = _quat_to_mat(data.xquat[wrist_id])
    t_wrist[:3, 3] = data.xpos[wrist_id]

    site_id = model.site("grasp_site").id
    t_site = np.eye(4)
    t_site[:3, :3] = data.site_xmat[site_id].reshape(3, 3)
    t_site[:3, 3] = data.site_xpos[site_id]
    return t_wrist, t_site


def place_hand_for_knife_grasp(spec: mujoco.MjSpec, knife_pos: np.ndarray, knife_quat: np.ndarray) -> None:
    """Set rh_forearm's (fixed) pos/quat from a hybrid of this hand's own
    measured grasp geometry and the knife's own known geometry.

    An earlier version of this function used real2sim's T_HAND_KNIFE_REFINED
    (06b_align/canonical_grasp_result.json, the tracked-human-wrist-to-knife
    transform) directly for both translation AND rotation. Translation alone
    was already unusable: fit on the tracked *human* wrist frame, and a
    human hand's wrist-to-fingertip proportions are nothing like the Shadow
    Hand's -- composing it straight through put rh_palm ~15cm from the
    knife, with fingers only ~8-9cm long. Rotation looked more promising in
    principle (a direction, not a bone-length-dependent distance) but
    empirically also failed: running the contact-driven closing sweep with
    that rotation moved every fingertip *away* from the knife, not toward it
    (measured directly -- fingertip-to-handle distance grew monotonically
    through the sweep instead of shrinking). A human wrist's local axis
    convention and this rig's rh_wrist convention just aren't the same
    frame, and nothing here establishes a mapping between them.

    So both translation AND rotation are now grounded in direct measurement
    instead: translation lands rh_palm's "grasp_site" (built into the
    vendored MJCF) exactly on KNIFE_GRASP_ANCHOR_LOCAL -- a chef's-pinch
    choke-up point near the bolster, not the handle midpoint, from the
    knife's own geometry; rotation uses
    _PALM_WORLD_ROTATION, itself derived from this hand's own measured
    single-finger-curl probe (see that constant's comment), not any
    cross-model retarget.

    Still only approximate -- skills.hold_knife()'s contact-driven
    finger-closing pass does the remaining fine correction, same as before.
    Runs once at scene-build time, not a live IK target (the "fixed base"
    mounting choice).
    """
    knife_mat = _quat_to_mat(np.asarray(knife_quat, dtype=float))
    knife_pos = np.asarray(knife_pos, dtype=float)

    _, t_forearm_site_rest = _rest_pose_transforms()
    # grasp_site has no quat of its own relative to rh_palm, so its measured
    # rest rotation IS rh_palm's rotation -- reused directly below as
    # R_forearm_palm_rest.
    r_forearm_palm_rest = t_forearm_site_rest[:3, :3]
    # T_world_palm = T_world_forearm @ T_forearm_palm_rest, so
    # R_world_forearm = R_world_palm @ R_forearm_palm_rest^T.
    forearm_rotation = _PALM_WORLD_ROTATION @ r_forearm_palm_rest.T

    target_site_world = knife_mat @ KNIFE_GRASP_ANCHOR_LOCAL + knife_pos
    forearm_pos = target_site_world - forearm_rotation @ t_forearm_site_rest[:3, 3]

    forearm = spec.body("rh_forearm")
    forearm.pos = forearm_pos.tolist()
    forearm.quat = _mat_to_quat(forearm_rotation).tolist()


def build_scene(
    knife_pos: np.ndarray = KNIFE_POS,
    knife_rotation: np.ndarray = _KNIFE_WORLD_ROTATION,
) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjSpec]:
    """Load the hand, add the board + knife, place the (fixed-base) hand
    relative to the knife, and compile. Returns (model, data, spec)."""
    knife_quat = _mat_to_quat(knife_rotation)

    spec = load_spec()
    add_board(spec, BOARD_POS, _mat_to_quat(BOARD_WORLD_ROTATION))
    add_knife(spec, knife_pos, knife_quat)
    add_grasp_weld(spec)
    place_hand_for_knife_grasp(spec, knife_pos, knife_quat)

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, spec


def print_scene_summary(model: mujoco.MjModel) -> None:
    print("=== Bodies ===")
    for i in range(model.nbody):
        print(f"  [{i}] {model.body(i).name}")
    print("=== Actuators ===")
    for i in range(model.nu):
        print(f"  [{i}] {model.actuator(i).name}")


if __name__ == "__main__":
    model, data, spec = build_scene()
    print_scene_summary(model)
