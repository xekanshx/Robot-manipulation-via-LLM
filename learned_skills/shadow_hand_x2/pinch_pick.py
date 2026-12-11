def pinch_pick(name, lift=0.12, hold_s=1.5, verbose=False):
    """Pinch a small object from above with the Shadow Hand thumb and index, then lift it."""
    import math

    if profile()["id"] != "shadow_hand_x2":
        raise RuntimeError("pinch_pick is calibrated for Shadow Hand x2")
    log = print if verbose else lambda *args: None
    obj = next((o for o in objects() if o.get("name") == name), None)
    if obj is None:
        raise RuntimeError(f"{name} is not visible")
    points, table = [], []
    for cam in calibration():
        d = depth(cam)
        valid = np.isfinite(d) & (d > 0)
        p, _ = cloud(cam)
        seg = segment(cam)[valid]
        points.append(p[seg == obj["label"]])
        table.append(p[seg == "table"][:, 2])
    P = np.concatenate(points)
    tz = np.concatenate(table)
    table_z = float(np.median(tz[tz > np.percentile(tz, 50)])) if len(tz) > 100 else 0.75
    P = P[P[:, 2] > table_z + 0.001]
    if len(P) < 20:
        raise RuntimeError(f"too few camera points for {name}")
    if len(P) > 6000:
        P = P[::len(P) // 6000 + 1]
    xy = P[:, :2]
    centre = (np.percentile(xy, 5, axis=0) + np.percentile(xy, 95, axis=0)) / 2
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    axis = vectors[:, -1]
    projection = (xy - centre) @ axis
    span = float(np.percentile(projection, 95) - np.percentile(projection, 5))
    # Prefer the thinner half of a utensil: the bowl/tines are much wider than its handle.
    halves = [xy[projection < 0], xy[projection >= 0]]
    widths = [float(np.ptp(h @ np.array([-axis[1], axis[0]]))) if len(h) else 1.0 for h in halves]
    grip_xy = centre + axis * ((-0.22 if widths[0] < widths[1] else 0.22) * span)
    near_grip = P[np.linalg.norm(P[:, :2] - grip_xy, axis=1) < 0.014]
    local_top = float(np.percentile(near_grip[:, 2], 90)) if len(near_grip) else float(np.percentile(P[:, 2], 90))
    target_z = max(table_z + 0.025, local_top + 0.005)
    bases = observe()["arm_bases"]
    side = min(bases, key=lambda s: np.linalg.norm(grip_xy - np.asarray(bases[s][:2])))
    use_arm(side)
    gripper("pinch")
    obs = observe()
    offset = np.asarray(obs["pinch_tcp_offset_m"])
    p0 = np.asarray(obs["tcp"]["pos"])
    q0 = obs["tcp"]["quat"]
    start_z = obj["centroid"][2]

    def quaternion(R):
        q = np.empty(4)
        # MuJoCo's quaternion conversion is unavailable in the skill sandbox.
        w = math.sqrt(max(1e-12, 1 + np.trace(R))) / 2
        if w > 0.05:
            return [w, (R[2, 1] - R[1, 2]) / (4*w),
                    (R[0, 2] - R[2, 0]) / (4*w), (R[1, 0] - R[0, 1]) / (4*w)]
        i = int(np.argmax(np.diag(R)))
        j, k = (i+1) % 3, (i+2) % 3
        r = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = r/4, (R[j, i] + R[i, j])/r, (R[k, i] + R[i, k])/r
        return [(R[k, j] - R[j, k])/r, *v]

    failures = []
    for direction in (axis, -axis):
        f = np.array([direction[0], direction[1], 0.0])
        n = np.array([0.0, 0.0, -1.0])
        s = np.cross(n, f)
        pitch = 0.6
        f, n = math.cos(pitch)*f + math.sin(pitch)*n, -math.sin(pitch)*f + math.cos(pitch)*n
        R = np.column_stack((f, s, n))
        q = quaternion(R)
        grasp = np.array([*grip_xy, target_z]) - R @ offset
        pre = grasp + np.array([0.0, 0.0, 0.07])
        safe = min(max(p0[2], pre[2]) + 0.04, 1.0)
        paths = [[{"t": 2.0, "pos": [p0[0], p0[1], safe], "quat": q0},
                  {"t": 5.0, "pos": [p0[0], p0[1], safe], "quat": q},
                  {"t": 7.0, "pos": [pre[0], pre[1], safe], "quat": q},
                  {"t": 8.5, "pos": pre.tolist(), "quat": q},
                  {"t": 10.0, "pos": grasp.tolist(), "quat": q, "allow_object_contact": True}],
                 [{"t": 4.0, "pos": pre.tolist(), "quat": q},
                  {"t": 6.0, "pos": grasp.tolist(), "quat": q, "allow_object_contact": True}]]
        reached = False
        for path in paths:
            try:
                check = check_collision(path)
                if check["ok"]:
                    execute(path)
                    reached = True
                    break
                failures.append(check["reason"])
            except MotionRefused as exc:
                failures.append(str(exc))
        if not reached:
            continue
        log("pinch", side, name, "target", grip_xy, target_z)
        gripper("close", force=profile()["grip_force_max_n"])
        hold(0.3)
        if not observe()["grasped"]:
            failures.append("thumb and index missed")
            gripper("pinch")
            execute([{"t": 1.0, "pos": pre.tolist(), "quat": q, "allow_object_contact": True}])
            continue
        p = observe()["tcp"]["pos"]
        execute([{"t": 2.5, "pos": [p[0], p[1], p[2] + lift],
                  "quat": q, "allow_object_contact": True}])
        hold(hold_s)
        now = next((o for o in objects() if o.get("name") == name), None)
        rose = now["centroid"][2] - start_z if now else 0.0
        if observe()["grasped"] and rose >= 0.08:
            return {"arm": side, "rise_m": rose}
        failures.append(f"slipped or rose only {rose:.3f} m")
        break
    raise RuntimeError(f"pinch_pick failed for {name}: {', '.join(failures)}")
