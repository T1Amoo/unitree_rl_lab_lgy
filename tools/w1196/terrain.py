"""Continuous slope from legs_rl_lab rough/sim2sim.py, upstream attribution in deploy/UPSTREAM.txt."""
import mujoco
import numpy as np

PLATFORM_LENGTH = 0.60

PLATFORM_RGBA = (1.0, 0.8, 0.05, 1.0)

RAMP_START = 2.0

RAMP_WIDTH = 2.0

RAMP_RUN = 2.0

RAMP_HEIGHT = 0.20

RAMP_THICKNESS = 0.30

RAMP_RGBA = (0.55, 0.5, 0.45, 1.0)

def add_terrain(spec):
    """用单一凸棱柱连接上下坡与平台，避免分块内部端面产生横向接触力。"""
    up_end = RAMP_START + RAMP_RUN
    down_start = up_end + PLATFORM_LENGTH
    end = down_start + RAMP_RUN
    profile = [(RAMP_START, -RAMP_THICKNESS), (end, -RAMP_THICKNESS),
               (end, 0.0), (down_start, RAMP_HEIGHT),
               (up_end, RAMP_HEIGHT), (RAMP_START, 0.0)]
    vertices = [[x, y, z] for y in (-RAMP_WIDTH / 2, RAMP_WIDTH / 2) for x, z in profile]
    spec.add_mesh(name="ramp_course_mesh", uservert=np.asarray(vertices).ravel().tolist())
    spec.worldbody.add_geom(
        name="ramp_course", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="ramp_course_mesh",
        rgba=list(RAMP_RGBA), contype=1, conaffinity=1, group=0,
    )
    # 仅用于着色；抬高 0.2mm 避免共面闪烁，碰撞仍使用完整坡体。
    spec.worldbody.add_geom(
        name="platform_color", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[(up_end + down_start) / 2, 0.0, RAMP_HEIGHT + 0.0001],
        size=[PLATFORM_LENGTH / 2, RAMP_WIDTH / 2, 0.0001],
        rgba=list(PLATFORM_RGBA), contype=0, conaffinity=0, group=2,
    )

def _check_terrain():
    """用 MuJoCo 射线检查上下坡、平台及接缝两侧，并检查坡面接触法向。"""
    spec = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom type="plane" size="10 10 0.1"/></worldbody></mujoco>'
    )
    add_terrain(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rise = RAMP_HEIGHT
    # 射线避开 mesh 共享边的浮点歧义；精确接缝另用下方接触检查覆盖。
    epsilon = 1e-6
    samples = [(RAMP_START - epsilon, 0.0)]
    samples += [(RAMP_START + s, rise * s / RAMP_RUN)
                for s in (epsilon, RAMP_RUN / 2, RAMP_RUN - epsilon)]
    x = RAMP_START + RAMP_RUN
    samples += [(x + s, rise) for s in (epsilon, PLATFORM_LENGTH / 2, PLATFORM_LENGTH - epsilon)]
    x += PLATFORM_LENGTH
    samples += [(x + s, rise * (1 - s / RAMP_RUN))
                for s in (epsilon, RAMP_RUN / 2, RAMP_RUN - epsilon)]
    samples.append((x + RAMP_RUN + epsilon, 0.0))
    geom_id = np.zeros(1, dtype=np.int32)
    collision_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    for sample_x, height in samples:
        for y in (-RAMP_WIDTH / 2 - epsilon, -RAMP_WIDTH / 2 + epsilon, 0.0, RAMP_WIDTH / 2 - epsilon,
                  RAMP_WIDTH / 2 + epsilon):
            expected = height if abs(y) < RAMP_WIDTH / 2 else 0.0
            distance = mujoco.mj_ray(model, data, np.array([sample_x, y, rise + 1.0]),
                                    np.array([0.0, 0.0, -1.0]), collision_groups, 1, -1, geom_id)
            assert distance >= 0.0 and np.isclose(rise + 1.0 - distance, expected, atol=1e-8), (
                sample_x, y, expected, rise + 1.0 - distance
            )
    assert model.ngeom == 3  # 地面、连续坡体和无碰撞的着色面

    # 原 10mm 薄板在脚底球心穿过中面后会产生向下接触；复现该侵入量。
    assert RAMP_THICKNESS > 0.0, "坡体底面必须埋入地面"
    probe = spec.worldbody.add_body(name="terrain_contact_probe")
    probe.add_freejoint()
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                   size=[0.0035, 0.0, 0.0], mass=1.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    ramp_id, probe_id = model.geom("ramp_course").id, model.geom("probe").id
    up_end = RAMP_START + RAMP_RUN
    down_start = up_end + PLATFORM_LENGTH
    contact_x = [RAMP_START + RAMP_RUN / 2, down_start + RAMP_RUN / 2]
    contact_x += [seam + offset for seam in (up_end, down_start) for offset in (-0.001, 0.0, 0.001)]
    for sample_x in contact_x:
        height = np.interp(sample_x, [RAMP_START, up_end, down_start, down_start + RAMP_RUN],
                           [0.0, rise, rise, 0.0])
        data.qpos[:3] = (sample_x, 0.0, height - 0.0055)
        mujoco.mj_forward(model, data)
        contacts = [c for c in data.contact if {c.geom1, c.geom2} == {ramp_id, probe_id}]
        assert contacts, f"侵入坡面 x={sample_x} 的探针必须产生接触"
        for contact in contacts:
            sign = 1.0 if contact.geom2 == probe_id else -1.0
            assert sign * contact.frame[2] > 0.99, "坡面及接缝接触法向必须向上"
    print(f"[sim2sim] 地形检查通过：上下坡/{PLATFORM_LENGTH:g}m平台高度、宽度及接缝正确，"
          "坡面和接缝侵入9mm仍向上支撑")
