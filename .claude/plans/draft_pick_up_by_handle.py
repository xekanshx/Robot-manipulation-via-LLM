def pick_up_by_handle(name, lift=0.15, hold_s=1.5, handle_max_w=0.04, gap=0.035):
    """Top-down grasp across the handle of a long tool (hammer-like), `gap` from the wide head."""
    import math
    obj = next(o for o in objects() if o.get("name") == name)
    pts = []
    for cam in ("cam_left", "cam_right", "cam_wrist"):
        d = depth(cam); valid = np.isfinite(d) & (d > 0)
        p, _ = cloud(cam); pts.append(p[(segment(cam) == obj["label"])[valid]])
    P = np.concatenate(pts); P = P[P[:, 2] > obj["min_z"] + 0.002]
    c = P[:, :2].mean(0); X = P[:, :2] - c
    u = np.linalg.eigh(X.T @ X)[1][:, -1]; v = np.array([-u[1], u[0]])
    s, t = X @ u, X @ v
    bins = []
    for b in np.arange(s.min(), s.max(), 0.01):
        m = (s >= b) & (s < b + 0.01)
        if m.sum() > 20:
            bins.append((b + 0.005, np.ptp(t[m]), (t[m].min() + t[m].max()) / 2, P[m, 2].max()))
    wide = [b for b in bins if b[1] > handle_max_w]
    if not wide:
        raise RuntimeError(f"{name}: no wide head found")
    head_lo, head_hi = min(b[0] for b in wide), max(b[0] for b in wide)
    # Handle runs away from the head toward whichever end has more narrow bins.
    narrow_hi = [b for b in bins if b[0] > head_hi and b[1] <= handle_max_w]
    narrow_lo = [b for b in bins if b[0] < head_lo and b[1] <= handle_max_w]
    if len(narrow_hi) >= len(narrow_lo):
        target, handle = head_hi + 0.005 + gap, narrow_hi
    else:
        target, handle = head_lo - 0.005 - gap, narrow_lo
    if not handle:
        raise RuntimeError(f"{name}: no handle narrower than {handle_max_w*100:.0f} cm")
    sb, w, tm, top = min(handle, key=lambda b: abs(b[0] - target))
    x, y = c + sb * u + tm * v
    q0 = observe()["tcp"]["quat"]
    wq, a, b_, cq = q0
    finger = math.atan2(1 - 2 * (a * a + cq * cq), 2 * (a * b_ - wq * cq))
    close_dir = math.atan2(v[1], v[0])
    yaw = (close_dir - finger + math.pi / 2) % math.pi - math.pi / 2
    cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
    q = [cz * wq - sz * cq, cz * a - sz * b_, cz * b_ + sz * a, cz * cq + sz * wq]
    grasp_z = top + 0.055
    print(f"handle grasp at s={sb:.3f} xy=({x:.3f},{y:.3f}) width {w*100:.1f} cm top {top:.3f}")
    # Approach above, correct the arm's xy/z error there, then descend and correct again.
    goal = np.array([x, y, grasp_z + 0.12]); cmd = goal.copy()
    execute([{"t": 4.0, "pos": cmd.tolist(), "quat": q}])
    for _ in range(2):
        cmd = cmd + goal - np.array(observe()["tcp"]["pos"])
        execute([{"t": 1.0, "pos": cmd.tolist(), "quat": q}])
    goal = np.array([x, y, grasp_z]); cmd = cmd + np.array([0, 0, -0.12])
    execute([{"t": 5.0, "pos": cmd.tolist(), "quat": q, "allow_object_contact": True}])
    for _ in range(2):
        cmd = cmd + goal - np.array(observe()["tcp"]["pos"])
        execute([{"t": 0.7, "pos": cmd.tolist(), "quat": q, "allow_object_contact": True}])
    tcp = observe()["tcp"]["pos"]
    print("tcp err mm", np.round((np.array(tcp) - goal) * 1000, 1).tolist())
    gripper("close")
    if observe()["gripper_opening_m"] < 0.005:
        raise RuntimeError(f"missed {name}: gripper closed on nothing")
    p = observe()["tcp"]["pos"]
    execute([{"t": 3.0, "pos": [p[0], p[1], p[2] + lift], "quat": q, "allow_object_contact": True}])
    hold(hold_s)
    return {"offset": [float(x - tcp[0]), float(y - tcp[1])], "tcp_z": float(tcp[2]),
            "grip": observe()["gripper_opening_m"]}

