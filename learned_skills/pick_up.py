def pick_up(name, lift=0.15, hold_s=1.5):
    """Top-down grasp of an object whose narrowest footprint side fits the gripper, lift and hold.
    Returns {"offset": object xy minus TCP xy at grasp, "tcp_z": TCP height at grasp, "grip": finger opening}."""
    import math
    prof = profile()
    obj = next(o for o in objects() if o.get("name") == name)
    body = obj["label"]
    # The object's camera points (segment mask on each camera's depth).
    pts = []
    for cam in ("cam_left", "cam_right", "cam_wrist"):
        d = depth(cam)
        valid = np.isfinite(d) & (d > 0)
        p, _ = cloud(cam)
        pts.append(p[(segment(cam) == body)[valid]])
    pts = np.concatenate(pts)
    pts = pts[pts[:, 2] > obj["min_z"] + 0.005][:, :2]
    # Pixels at another object's edge can carry this object's label (seen: sphere points 15 cm
    # away, at a cylinder's foot): keep the cluster around the median, as objects() does.
    if len(pts) > 10:
        dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        pts = pts[dist <= max(0.035, 3 * np.median(dist))]
    x, y = (pts.min(axis=0) + pts.max(axis=0)) / 2 if len(pts) > 20 else obj["centroid"][:2]
    top = obj["max_z"]
    # Close the fingers along the direction where the footprint is narrowest.
    angles = np.radians(np.arange(0, 180, 2))
    widths = [np.ptp(pts @ np.array([math.cos(a), math.sin(a)])) for a in angles]
    best = int(np.argmin(widths))
    if widths[best] > prof["max_opening_m"] - 0.005:
        raise RuntimeError(f"{name} is {widths[best]*100:.1f} cm across at its narrowest; "
                           f"the gripper opens {prof['max_opening_m']*100:.0f} cm")
    q0 = observe()["tcp"]["quat"]
    w, a, b, c = q0
    finger = math.atan2(1 - 2 * (a * a + c * c), 2 * (a * b - w * c))  # hand y axis in xy
    yaw = (angles[best] - finger + math.pi / 2) % math.pi - math.pi / 2
    cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
    q = [cz * w - sz * c, cz * a - sz * b, cz * b + sz * a, cz * c + sz * w]
    # Pads ~2.5 cm below the top face, but the fingertips stay 4 mm above the object's bottom.
    grasp_z = max(top - 0.025, obj["min_z"] + prof["tcp_to_fingertip_m"] + 0.004)
    execute([{"t": 4.0, "pos": [x, y, grasp_z + 0.12], "quat": q},
             {"t": 6.0, "pos": [x, y, grasp_z], "quat": q, "allow_object_contact": True}])
    tcp = observe()["tcp"]["pos"]
    gripper("close")
    if not observe()["grasped"]:
        raise RuntimeError(f"missed {name}: gripper closed on nothing")
    p = observe()["tcp"]["pos"]
    execute([{"t": 3.0, "pos": [p[0], p[1], p[2] + lift], "quat": q, "allow_object_contact": True}])
    hold(hold_s)
    return {"offset": [float(x - tcp[0]), float(y - tcp[1])], "tcp_z": float(tcp[2]),
            "grip": observe()["gripper_opening_m"]}
