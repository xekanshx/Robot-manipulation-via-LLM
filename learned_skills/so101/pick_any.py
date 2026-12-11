def pick_any(name, lift=0.12, hold_s=1.5, max_tries=4, verbose=False):
    """SO-101 general grasp (rotating jaw): candidate grasps from the camera points (any part narrow
    enough for the jaw, with room for both jaws), straight down where the arm can point down, else
    with the approach tilted away from the base (35 or 55 deg, closing across the bearing). The fixed
    jaw goes just beside the object and the moving jaw closes it onto it. Ranks by geometry plus this
    robot's grasp memory; on a miss or slip records why and tries the next one.
    Returns {"offset": object xy minus TCP xy, "tcp_z", "grip", "tries", "force_n", "tilt_deg"}."""
    import math
    import hashlib
    from llm_policy_maker import grasp_memory as GM

    ROBOT = "so101"
    sdk = remember.__self__
    writes = bool(sdk.memory_writes)
    key = GM.object_key(name)
    fp = hashlib.sha1(np.round(sdk.env.data.qpos, 5).tobytes() + name.encode() + ROBOT.encode()).hexdigest()[:16]
    rows, n_before = GM.snapshot(fp)
    tag = {"episode": fp, "n_before": n_before, "robot": ROBOT}
    prof = profile()
    if prof.get("end_effector") != "jaw_gripper":
        raise RuntimeError(f"this pick_any needs a jaw gripper, this robot has {prof.get('end_effector')}")
    TIP = prof["tcp_to_fingertip_m"]          # fingertips reach this far beyond the TCP along the approach
    PAD_H = prof["pad_height_m"]
    OPEN = prof["max_opening_m"]
    FT, FHW = prof["finger_thickness_m"], prof["finger_half_width_m"]
    CLEAR = 0.004                             # fixed jaw stops this far from the object
    TILTS = (0.0, 35.0, 55.0)
    # The fixed jaw's face leans ~22 deg (tan = 0.4) toward its tip. Closing along the bearing with
    # the approach tilted that much toward the moving jaw stands the face upright, flat on the object.
    FACE_TILT = math.degrees(math.atan(0.4))
    base = np.array(observe()["arm_bases"]["main"][:2])
    cams = list(calibration())
    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)

    def perceive():
        obj = next((o for o in objects() if o.get("name") == name), None)
        if obj is None:
            raise RuntimeError(f"{name} is not visible")
        pts, tz = [], []
        for cam in cams:
            d = depth(cam)
            valid = np.isfinite(d) & (d > 0)
            p, _ = cloud(cam)
            seg = segment(cam)[valid]
            pts.append(p[seg == obj["label"]])
            tz.append(p[seg == "table"][:, 2])
        tz = np.concatenate(tz)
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
        centres = [(x, y) for x in np.arange(lo_xy[0], hi_xy[0] + 1e-6, 0.008)
                   for y in np.arange(lo_xy[1], hi_xy[1] + 1e-6, 0.008)
                   if np.min(np.sum((xy - (x, y)) ** 2, axis=1)) < 0.006 ** 2]
        if len(centres) > 60:
            centres = centres[:: len(centres) // 60 + 1]
        out = {}
        for c in centres:
            c = np.asarray(c)
            bear = c - base
            bear = bear / max(np.linalg.norm(bear), 1e-6)
            perp = np.array([-bear[1], bear[0]])
            # (closing direction angle, approach tilt, horizontal direction the approach tilts toward)
            dirs = [(math.radians(t), 0.0, bear) for t in range(0, 360, 15)]
            dirs += [(math.atan2(s * perp[1], s * perp[0]), tl, bear) for s in (1, -1) for tl in TILTS[1:]]
            dirs += [(math.atan2(s * bear[1], s * bear[0]), FACE_TILT, s * bear) for s in (1, -1)]
            for theta, tilt, a_dir in dirs:
                d = np.array([math.cos(theta), math.sin(theta)])   # fixed jaw -> moving jaw
                e = np.array([-d[1], d[0]])
                rel = xy - c
                a, b = rel @ d, rel @ e
                slab = np.abs(b) < FHW
                if slab.sum() < 8:
                    continue
                # a corner or wedge: the two halves of the jaw width see very different extents, and the
                # object squeezes out sideways when the jaws close
                halves = [a[slab & (b < 0)], a[slab & (b >= 0)]]
                if min(len(h) for h in halves) < 4:
                    continue
                lateral = abs(np.ptp(halves[0]) - np.ptp(halves[1]))
                if lateral > 0.016:
                    continue
                a_sl, z_sl = a[slab], P[slab, 2]
                ct = math.cos(math.radians(tilt))
                zc_min = table_z + TIP * ct + 0.004
                levels = np.arange(zc_min, z_sl.max() - 0.002, 0.006)
                levels = levels if len(levels) else np.array([zc_min])

                def cluster_at(zc):
                    band = np.abs(z_sl - zc) < PAD_H / 2
                    if band.sum() < 5:
                        return None
                    a_b = np.sort(a_sl[band])
                    gaps = np.where(np.diff(a_b) > FT + 0.004)[0]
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
                    ow = OPEN  # planned and approached with the jaw fully open
                    tip = zc - TIP * ct
                    f0 = lo - CLEAR
                    jaw = (np.abs(b) < FHW + 0.003) & (P[:, 2] > tip + 0.002)
                    # fixed jaw column: nothing of the object beside it, above the fingertips
                    if (jaw & (a > f0 - FT - 0.004) & (a < f0)).any():
                        continue
                    # everything between the jaws above the fingertips (e.g. a box's top face when the
                    # cameras see only its near side) must fit, or the moving jaw lands on the object
                    inside = jaw & (a >= f0) & (a < f0 + ow + FT + 0.004)
                    hi = max(hi, float(a[inside].max())) if inside.any() else hi
                    width = hi - lo
                    if width < 0.004 or width + CLEAR + 0.008 > ow:
                        continue
                    overlap = min(top_b, zc + PAD_H / 2) - max(bottom_b, zc - PAD_H / 2)
                    if overlap < 0.003:
                        continue
                    nb = [slices[j] for j in (i - 1, i + 1) if 0 <= j < len(slices) and slices[j] is not None]
                    taper = max((abs((n[1] - n[0]) - width) for n in nb), default=0.0)
                    score_h = -8.0 * taper - 0.5 * abs(width - 0.025)
                    if best is None or score_h > best[0]:
                        best = (score_h, zc, lo, hi, width, overlap, taper, ow)
                if best is None:
                    continue
                _, zc, lo, hi, width, overlap, taper, ow = best
                g = c + d * (lo + hi) / 2                      # object grasp centre
                tcp_xy = c + d * (lo - CLEAR)                 # fixed jaw face
                feats = {"width": width / OPEN,
                         "offset": min(np.linalg.norm(g - centre) / half_len, 1.5),
                         "angle": abs(math.degrees(math.acos(min(1.0, abs(float(d @ u)))))) / 90,
                         "overlap": min(overlap, PAD_H) / PAD_H,
                         "height": min((zc - table_z) / height, 1.5),
                         "taper": min(taper / 0.01, 1.5)}
                # wide grasps are wedges: both jaw faces lean, and the object squeezes out
                score = (-1.6 * feats["offset"] - 2.0 * feats["width"] + 1.0 * feats["overlap"] - 40.0 * lateral
                         - 0.4 * math.radians(tilt) + (0.4 if tilt == FACE_TILT else 0.0))
                cell = (round(g[0] / 0.015), round(g[1] / 0.015), round(math.degrees(theta) / 15) % 24, tilt)
                if cell not in out or out[cell]["base"] < score:
                    out[cell] = {"xy": g, "tcp_xy": tcp_xy, "d": d, "theta": theta, "tilt": tilt, "tcp_z": zc,
                                 "a_dir": np.asarray(a_dir), "open": ow, "feats": feats, "base": score}
        return list(out.values())

    def frame(c):
        """TCP quaternion and approach axis: z = approach, y = closing direction."""
        t = math.radians(c["tilt"])
        a = c["a_dir"]
        z = np.array([a[0] * math.sin(t), a[1] * math.sin(t), -math.cos(t)])
        y = np.array([c["d"][0], c["d"][1], 0.0])
        y = y - (y @ z) * z
        y = y / np.linalg.norm(y)
        x = np.cross(y, z)
        R = np.column_stack([x, y, z])
        w = math.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if w > 0.05:
            q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
        else:  # near a half turn: largest diagonal
            i = int(np.argmax(np.diag(R)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
            v = [0.0, 0.0, 0.0]
            v[i] = s / 4
            v[j] = (R[j, i] + R[i, j]) / s
            v[k] = (R[k, i] + R[i, k]) / s
            q = [(R[k, j] - R[j, k]) / s, *v]
        return [float(v) for v in q], z

    def retreat(ow):
        gripper(min(OPEN, ow))
        hold(0.3)
        p = observe()["tcp"]["pos"]
        q = observe()["tcp"]["quat"]
        try:
            execute([{"t": 1.0, "pos": [p[0], p[1], p[2] + 0.06], "quat": q, "allow_object_contact": True}])
        except MotionRefused:
            pass

    def rise(dz, t):
        """Lift the TCP by dz. High over the table the jaws cannot point straight down, so the
        approach tilts away from the base (pivoting about the TCP) until the lift is reachable.
        Returns the rise achieved."""
        p = np.array(observe()["tcp"]["pos"])
        q0 = np.array(observe()["tcp"]["quat"])
        bear = p[:2] - base
        bear = bear / max(np.linalg.norm(bear), 1e-6)
        k = np.cross([bear[0], bear[1], 0.0], [0.0, 0.0, 1.0])   # turns the approach toward +bearing
        for frac in (1.0, 0.8, 0.6):
            for tilt in (0, 20, 35, 50):
                h = math.radians(tilt) / 2
                r = np.array([math.cos(h), *(k * math.sin(h))])
                q = [r[0] * q0[0] - r[1:] @ q0[1:], *(r[0] * q0[1:] + q0[0] * r[1:] + np.cross(r[1:], q0[1:]))]
                wp = [{"t": t, "pos": [p[0], p[1], p[2] + dz * frac], "quat": [float(v) for v in q],
                       "allow_object_contact": True}]
                try:
                    execute(wp)
                    return dz * frac
                except MotionRefused:
                    continue
        return 0.0

    tried, failures = [], []
    force = prof["grip_force_default_n"]
    for attempt in range(max_tries):
        if observe()["remaining_s"] < 8.0:
            failures.append("out of sim time")
            break
        if observe()["gripper_opening_m"] < OPEN - 0.003:
            gripper("open")  # plan with the jaw where it will be on the approach
        obj, P, table_z = perceive()
        if len(P) < 30:
            raise RuntimeError(f"{name}: too few camera points to plan a grasp")
        cands = candidates(P, table_z)
        top = float(P[:, 2].max())
        for c in cands:
            c["prior"] = GM.prior(key, c["feats"], rows, robot=ROBOT)
            near = any(np.linalg.norm(c["xy"] - t["xy"]) < 0.015
                       and abs((c["theta"] - t["theta"] + math.pi) % (2 * math.pi) - math.pi) < math.radians(20)
                       for t in tried)
            c["score"] = c["base"] + 2.0 * c["prior"] - (10 if near else 0)
        cands.sort(key=lambda c: -c["score"])
        log(f"{len(cands)} candidates from {len(P)} points")
        chosen = None
        for c in cands[:40]:
            q, z = frame(c)
            tcp = np.array([c["tcp_xy"][0], c["tcp_xy"][1], c["tcp_z"]])
            # back off along the approach just far enough for the fingertips to clear the top
            ct = max(-z[2], 0.3)
            k = max(0.03, (top + 0.015 - c["tcp_z"]) / ct + TIP)
            pre = tcp - z * k
            path = [{"t": 3.0, "pos": pre.tolist(), "quat": q},
                    {"t": 5.0, "pos": tcp.tolist(), "quat": q, "allow_object_contact": True}]
            try:
                res = check_collision(path)
                ok, why = res["ok"], res["reason"]
            except Exception as exc:
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if not ok:
                log(f"  refused: {why}")
                continue
            chosen, c["path"] = c, path
            break
        if chosen is None:
            break
        c = chosen
        tried.append(c)
        log(f"try {attempt + 1}: xy=({c['xy'][0]:.3f},{c['xy'][1]:.3f}) angle={math.degrees(c['theta']):.0f} "
            f"tilt={c['tilt']:.0f} width={c['feats']['width'] * OPEN * 100:.1f}cm z={(c['tcp_z'] - table_z) * 100:.1f}cm "
            f"of {(top - table_z) * 100:.1f}cm prior={c['prior']:+.2f}")
        z_before = obj["centroid"][2]
        execute(c["path"])
        tcp = observe()["tcp"]["pos"]
        # a full-torque squeeze pops thin, light objects (a 6 g tube) out sideways from the rounded jaws
        if c["feats"]["width"] * OPEN < 0.013:
            force = min(force, 20.0)
        gripper("close", force=force)
        hold(0.2)
        log(f"  closed: opening {observe()['gripper_opening_m'] * 1000:.1f} mm, grasped {observe()['grasped']}")
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "missed", "closed on nothing", writes=writes, extra={"force_n": force, **tag})
            failures.append("missed")
            retreat(c["open"])
            continue
        got = rise(0.03, 0.8)
        hold(0.3)
        now = next((o for o in objects() if o.get("name") == name), None)
        rose = (now["centroid"][2] - z_before) if now else 0.0
        log(f"  test lift: TCP up {got * 1000:.0f} mm, object up {rose * 1000:.0f} mm, grasped {observe()['grasped']}")
        if not observe()["grasped"] or rose < 0.015:
            GM.record(key, c["feats"], "slipped", "slipped on the test lift", writes=writes,
                      extra={"force_n": force, **tag})
            failures.append("slipped")
            force = min(prof["grip_force_max_n"], force * 2)
            retreat(c["open"])
            continue
        rise(lift - 0.03, 2.0)
        hold(hold_s)
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "dropped", "fell out while lifted", writes=writes, extra={"force_n": force, **tag})
            failures.append("dropped")
            force = min(prof["grip_force_max_n"], force * 2)
            gripper(OPEN)
            hold(0.8)
            continue
        GM.record(key, c["feats"], "success", "", writes=writes, extra={"force_n": force, **tag})
        return {"offset": [float(c["xy"][0] - tcp[0]), float(c["xy"][1] - tcp[1])], "tcp_z": float(tcp[2]),
                "grip": observe()["gripper_opening_m"], "tries": attempt + 1, "force_n": force,
                "tilt_deg": c["tilt"]}
    why = ", ".join(failures) if failures else "no reachable candidate passed the collision check"
    raise RuntimeError(f"could not pick up {name} after {len(tried)} tries ({why})")
