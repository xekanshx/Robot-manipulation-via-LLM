def pick_any(name, lift=0.15, hold_s=1.5, max_tries=4, verbose=False):
    """General top-down grasp for any object: generates candidate grasps from the camera points
    (any part narrow enough for the fingers, e.g. a handle, with room for both fingers), ranks them by
    geometry plus the grasp memory of past attempts, and tries them in order: grasp, 3 cm test lift,
    and on a miss or slip records why and tries the next one. Returns the same dict as pick_up:
    {"offset": object xy minus TCP xy, "tcp_z": TCP height at grasp, "grip": finger opening, "tries": n}."""
    import math
    from llm_policy_maker import grasp_memory as GM

    sdk = remember.__self__
    writes = bool(sdk.memory_writes)
    key = GM.object_key(name)
    import hashlib
    fp = hashlib.sha1(np.round(sdk.env.data.qpos, 5).tobytes() + name.encode()).hexdigest()[:16]
    rows, n_before = GM.snapshot(fp)  # frozen for this call, so replays choose the same grasps
    tag = {"episode": fp, "n_before": n_before}
    prof = profile()  # robot numbers: the TCP is the finger-pad centre
    if prof.get("end_effector") != "parallel_gripper":
        raise RuntimeError(f"pick_any needs a parallel gripper, this robot has {prof.get('end_effector')}")
    TCP_PAD = 0.0                            # TCP height above the pad centre
    TCP_TIP = prof["tcp_to_fingertip_m"]     # fingertips reach this far below the TCP
    PAD_H = prof["pad_height_m"]
    OPEN = prof["max_opening_m"]
    FINGER_T, FINGER_HW = 0.012, 0.011       # finger thickness (closing axis), half width
    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)

    def perceive():
        objs = objects()
        obj = next((o for o in objs if o.get("name") == name), None)
        if obj is None:
            raise RuntimeError(f"{name} is not visible")
        pts, tz = [], []
        for cam in ("cam_left", "cam_right", "cam_wrist"):
            d = depth(cam)
            valid = np.isfinite(d) & (d > 0)
            p, _ = cloud(cam)
            seg = segment(cam)[valid]
            pts.append(p[seg == obj["label"]])
            tz.append(p[seg == "table"][:, 2])
        tz = np.concatenate(tz)
        # table top = the dominant height of the table's own points (robust to a few mislabelled pixels)
        table_z = float(np.median(tz[tz > np.percentile(tz, 50)])) if len(tz) > 100 else 0.75
        P = np.concatenate(pts)
        P = P[P[:, 2] > table_z + 0.0015]
        if len(P) > 6000:
            P = P[:: len(P) // 6000 + 1]
        return obj, P, table_z

    def candidates(P, table_z):
        xy = P[:, :2]
        centre = xy.mean(axis=0)
        X = xy - centre
        u = np.linalg.eigh(X.T @ X)[1][:, -1]
        half_len = max(np.ptp(X @ u) / 2, 0.01)
        height = max(P[:, 2].max() - table_z, 0.005)
        lo_xy, hi_xy = xy.min(axis=0), xy.max(axis=0)
        gx = np.arange(lo_xy[0], hi_xy[0] + 1e-6, 0.008)
        gy = np.arange(lo_xy[1], hi_xy[1] + 1e-6, 0.008)
        centres = []
        for x in gx:
            for y in gy:
                if np.min(np.sum((xy - (x, y)) ** 2, axis=1)) < 0.006 ** 2:
                    centres.append((x, y))
        if len(centres) > 80:
            centres = centres[:: len(centres) // 80 + 1]
        out = {}
        for theta in np.radians(np.arange(0, 180, 15)):
            d = np.array([math.cos(theta), math.sin(theta)])
            e = np.array([-d[1], d[0]])
            for c in centres:
                rel = xy - c
                a, b = rel @ d, rel @ e
                slab = np.abs(b) < FINGER_HW
                if slab.sum() < 8:
                    continue
                a_sl, z_sl = a[slab], P[slab, 2]
                top_all = z_sl.max()
                zc_min = table_z + TCP_TIP + 0.003 - TCP_PAD
                best = None
                # grasp heights from low to high: each is a pad-height slice of the object
                levels = np.arange(zc_min, top_all - 0.002, 0.006)
                levels = levels if len(levels) else np.array([zc_min])

                def cluster_at(zc):
                    band = np.abs(z_sl - zc) < PAD_H / 2
                    if band.sum() < 5:
                        return None
                    a_b = np.sort(a_sl[band])
                    gaps = np.where(np.diff(a_b) > FINGER_T + 0.004)[0]
                    i0 = int(np.argmin(np.abs(a_b)))
                    start = gaps[gaps < i0].max() + 1 if np.any(gaps < i0) else 0
                    stop = gaps[gaps >= i0].min() + 1 if np.any(gaps >= i0) else len(a_b)
                    return a_b[start], a_b[stop - 1], z_sl[band].min(), z_sl[band].max()

                slices = [cluster_at(zc) for zc in levels]
                best = None
                for i, zc in enumerate(levels):
                    cl = slices[i]
                    if cl is None:
                        continue
                    lo, hi, bottom_b, top_b = cl
                    width = hi - lo
                    if width < 0.004 or width > OPEN - 0.005:
                        continue
                    tcp_z = zc + TCP_PAD
                    tip = tcp_z - TCP_TIP
                    # finger columns: nothing of the object between the fingertips and the hand
                    col = (np.abs(b) < FINGER_HW + 0.003) & (P[:, 2] > tip + 0.002) & (
                        ((a > lo - FINGER_T - 0.005) & (a < lo - 0.001)) | ((a > hi + 0.001) & (a < hi + FINGER_T + 0.005)))
                    if col.any():
                        continue
                    overlap = min(top_b, zc + PAD_H / 2) - max(bottom_b, zc - PAD_H / 2)
                    if overlap < 0.003:
                        continue
                    # taper: walls that lean (width changing with height) squeeze the object out
                    nb = [slices[j] for j in (i - 1, i + 1) if 0 <= j < len(slices) and slices[j] is not None]
                    taper = max((abs((n[1] - n[0]) - width) for n in nb), default=0.0)
                    score_h = -8.0 * taper - 0.5 * abs(width - 0.03) - 20.0 * max(0.0, width - (OPEN - 0.012))
                    if best is None or score_h > best[0]:
                        best = (score_h, zc, lo, hi, width, overlap, tcp_z, taper)
                if best is None:
                    continue
                _, zc, lo, hi, width, overlap, tcp_z, taper = best
                g = np.asarray(c) + d * (lo + hi) / 2
                feats = {"width": width / OPEN,
                         "offset": min(np.linalg.norm(g - centre) / half_len, 1.5),
                         "angle": abs(math.degrees(math.acos(min(1.0, abs(float(d @ u)))))) / 90,
                         "overlap": min(overlap, PAD_H) / PAD_H,
                         "height": min((zc - table_z) / height, 1.5),
                         "taper": min(taper / 0.01, 1.5)}
                base = -1.6 * feats["offset"] - 0.6 * feats["width"] + 1.0 * feats["overlap"]
                cell = (round(g[0] / 0.015), round(g[1] / 0.015), round(math.degrees(theta) / 15) % 12)
                if cell not in out or out[cell]["base"] < base:
                    out[cell] = {"xy": g, "theta": theta, "tcp_z": tcp_z, "feats": feats, "base": base}
        return list(out.values())

    def quat_for(theta):
        w, a, b, c = observe()["tcp"]["quat"]
        finger = math.atan2(1 - 2 * (a * a + c * c), 2 * (a * b - w * c))  # hand y axis in xy
        yaw = (theta - finger + math.pi / 2) % math.pi - math.pi / 2
        cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
        return [cz * w - sz * c, cz * a - sz * b, cz * b + sz * a, cz * c + sz * w]

    def retreat():
        gripper("open")
        hold(0.4)
        p = observe()["tcp"]["pos"]
        execute([{"t": 1.0, "pos": [p[0], p[1], p[2] + 0.08], "quat": observe()["tcp"]["quat"],
                  "allow_object_contact": True}])

    tried, failures = [], []
    force = prof["grip_force_default_n"]
    for attempt in range(max_tries):
        if observe()["remaining_s"] < 6.0 + lift * 15:
            failures.append("out of sim time")
            break
        obj, P, table_z = perceive()
        if len(P) < 30:
            raise RuntimeError(f"{name}: too few camera points to plan a grasp")
        cands = candidates(P, table_z)
        for c in cands:
            c["prior"] = GM.prior(key, c["feats"], rows)
            # never retry what already failed in this call (same spot and angle)
            near = any(np.linalg.norm(c["xy"] - t["xy"]) < 0.015
                       and abs((c["theta"] - t["theta"] + math.pi / 2) % math.pi - math.pi / 2) < math.radians(20)
                       for t in tried)
            c["score"] = c["base"] + 2.0 * c["prior"] - (10 if near else 0)
        cands.sort(key=lambda c: -c["score"])
        log(f"{len(cands)} candidates from {len(P)} points")
        chosen = None
        for c in cands[:25]:
            q = quat_for(c["theta"])
            x, y = map(float, c["xy"])
            path = [{"t": 2.0, "pos": [x, y, c["tcp_z"] + 0.10], "quat": q},
                    {"t": 4.0, "pos": [x, y, c["tcp_z"]], "quat": q, "allow_object_contact": True}]
            try:
                res = check_collision(path)
                ok = res["ok"]
                why_refused = res["reason"]
            except Exception as exc:
                ok, why_refused = False, f"{type(exc).__name__}: {exc}"
            if not ok:
                log(f"  refused: {why_refused}")
            if ok:
                chosen, c["path"] = c, path
                break
        if chosen is None:
            break
        c = chosen
        tried.append(c)
        log(f"try {attempt + 1}: xy=({c['xy'][0]:.3f},{c['xy'][1]:.3f}) angle={math.degrees(c['theta']):.0f} "
            f"width={c['feats']['width'] * OPEN * 100:.1f}cm offset={c['feats']['offset']:.2f} prior={c['prior']:+.2f}")
        z_before = obj["centroid"][2]
        execute(c["path"])
        tcp = observe()["tcp"]["pos"]
        gripper("close", force=force)
        hold(0.2)
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "missed", "closed on nothing", writes=writes, extra={"force_n": force, **tag})
            failures.append("missed")
            retreat()
            continue
        p = observe()["tcp"]["pos"]
        q = observe()["tcp"]["quat"]
        execute([{"t": 0.8, "pos": [p[0], p[1], p[2] + 0.03], "quat": q, "allow_object_contact": True}])
        hold(0.3)
        now = next((o for o in objects() if o.get("name") == name), None)
        rose = (now["centroid"][2] - z_before) if now else 0.0
        if not observe()["grasped"] or rose < 0.015:
            GM.record(key, c["feats"], "slipped", "slipped on the test lift", writes=writes,
                      extra={"force_n": force, **tag})
            failures.append("slipped")
            force = min(prof["grip_force_max_n"], force * 2)  # squeeze harder next time
            retreat()
            continue
        p = observe()["tcp"]["pos"]
        execute([{"t": 2.0, "pos": [p[0], p[1], p[2] + lift - 0.03], "quat": q, "allow_object_contact": True}])
        hold(hold_s)
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "dropped", "fell out while lifted", writes=writes, extra={"force_n": force, **tag})
            failures.append("dropped")
            force = min(prof["grip_force_max_n"], force * 2)
            gripper("open")
            hold(0.8)  # let it land before looking again
            continue
        GM.record(key, c["feats"], "success", "", writes=writes, extra={"force_n": force, **tag})
        return {"offset": [float(c["xy"][0] - tcp[0]), float(c["xy"][1] - tcp[1])], "tcp_z": float(tcp[2]),
                "grip": observe()["gripper_opening_m"], "tries": attempt + 1, "force_n": force}
    why = ", ".join(failures) if failures else "no reachable candidate passed the collision check"
    raise RuntimeError(f"could not pick up {name} after {len(tried)} tries ({why})")
