def place_on(name, receiver, clearance=0.008, carry_s=2.5, verbose=False):
    """Put object `name` on top of, or into the cavity of, object `receiver` (a ball into a glass or cup, a
    block onto a box): measures the receiver's top (rim or top face) from the cameras, picks `name`
    (pick_up for compact objects, pick_any when pick_up refuses: handles, stems, crowded neighbours),
    carries it above everything on the table, lowers it until its bottom is `clearance` above the receiver's
    top, centred on that top, and lets go, so it settles into the cavity or onto the top.
    Returns {"released_at", "receiver_top_z", "receiver_centre", "grasp"}."""
    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)
    if name == receiver:
        raise ValueError("object and receiver must differ")

    def find(n):
        o = next((o for o in objects() if o.get("name") == n), None)
        if o is None:
            raise RuntimeError(f"{n} is not visible")
        return o

    def points_of(*labels):
        pts = {l: [] for l in labels}
        for cam in ("cam_left", "cam_right", "cam_wrist"):
            d = depth(cam)
            p, _ = cloud(cam)
            seg = segment(cam)[np.isfinite(d) & (d > 0)]
            for l in labels:
                pts[l].append(p[seg == l])
        return [np.concatenate(pts[l]) for l in labels]

    def clean(P):
        # a few table pixels at another object's foot can carry this object's label: keep the cluster
        # around the median (as objects() does) and drop points lying on the table
        P = P[P[:, 2] > table_z + 0.0015]
        if len(P) > 10:
            dist = np.linalg.norm(P[:, :2] - np.median(P[:, :2], axis=0), axis=1)
            P = P[dist <= max(0.035, 3 * np.median(dist))]
        return P

    rec, obj = find(receiver), find(name)
    R, O, T = points_of(rec["label"], obj["label"], "table")
    tz = T[:, 2]
    table_z = float(np.median(tz[tz > np.percentile(tz, 50)])) if len(tz) > 100 else 0.75
    R, O = clean(R), clean(O)
    for n, P in ((name, O), (receiver, R)):
        if len(P) < 30:
            raise RuntimeError(f"{n}: too few camera points")
    top_z = float(np.percentile(R[:, 2], 99.5))   # rim / top face, robust to a few stray points
    rim = R[R[:, 2] > top_z - 0.01]                # the top 1 cm: a rim ring or a top face
    centre = (rim[:, :2].min(axis=0) + rim[:, :2].max(axis=0)) / 2
    tallest = max(o["max_z"] for o in objects() if o.get("movable"))
    obj_centre = (O[:, :2].min(axis=0) + O[:, :2].max(axis=0)) / 2
    # The cameras never see an object's underside (a ball's lowest visible point is ~1/4 of its
    # diameter up): anything whose visible bottom is near the table is standing on the table.
    obj_bottom = float(np.percentile(O[:, 2], 0.5))
    if obj_bottom < table_z + 0.05:
        obj_bottom = table_z
    log(f"receiver top {top_z:.3f} centre {centre.round(3)}; object bottom {obj_bottom:.3f}")

    # pick_up pinches 2.5 cm under the top (a ball's equator), which holds through a long carry; pick_any
    # can pinch a ball above its equator, where it creeps out of the fingers within seconds. Anything
    # pick_up refuses before moving (too wide, or its approach would hit a neighbour) goes to pick_any.
    t0 = observe()["time_used_s"]
    try:
        got = pick_up(name, lift=0.05, hold_s=0.3)
    except Exception as exc:
        if observe()["time_used_s"] > t0:
            raise
        log(f"pick_up refused ({type(exc).__name__}: {exc}); using pick_any")
        got = pick_any(name, lift=0.05, hold_s=0.3)
    s = observe()["tcp"]
    q = s["quat"]
    below = got["tcp_z"] - obj_bottom              # the object's bottom hangs this far under the TCP
    # object centre relative to the TCP: both picks lift straight up and the hand does not turn
    rel = obj_centre - np.array(s["pos"][:2])
    x, y = (float(v) for v in centre - rel)
    carry_z = max(s["pos"][2], max(tallest, top_z) + below + 0.05)
    release_z = top_z + clearance + below
    log(f"below {below:.3f} rel {rel.round(3)} carry {carry_z:.3f} release {release_z:.3f}")
    p = s["pos"]
    execute([{"t": 1.0, "pos": [p[0], p[1], carry_z], "quat": q, "allow_object_contact": True},
             {"t": 1.0 + carry_s, "pos": [x, y, carry_z], "quat": q, "allow_object_contact": True}])
    if not observe()["grasped"]:
        raise RuntimeError(f"{name} slipped out while carrying")
    execute([{"t": 1.5, "pos": [x, y, release_z], "quat": q, "allow_object_contact": True}])
    hold(0.3)
    gripper(min(profile()["max_opening_m"], observe()["gripper_opening_m"] + 0.02))
    hold(0.6)
    p = observe()["tcp"]["pos"]
    execute([{"t": 1.0, "pos": [p[0], p[1], p[2] + 0.08], "quat": q, "allow_object_contact": True}])
    hold(1.0)
    return {"released_at": [x, y, float(release_z)], "receiver_top_z": top_z,
            "receiver_centre": [float(v) for v in centre], "grasp": got}
