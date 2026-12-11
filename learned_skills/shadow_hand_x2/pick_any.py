def pick_any(name, lift=0.12, hold_s=1.5, max_tries=4, verbose=False):
    """Shadow-hand general grasp (Shadow Hand x2 and the G1 share this code). Two kinds of grasp,
    planned from the camera points: a top grasp (palm down on the object's top, square to its faces,
    fingers and thumb close around it), preferred for objects under ~9 cm, and the Phase 3a side grasp
    (palm faces the object, thumb opposed, fingers wrap around it) at least 5 cm above the table,
    preferred for taller ones. The nearer arm goes first; the idle hand is parked out of the way.
    Each candidate goes up to a safe height, turns the hand there, comes down to the object, closes
    thumb then fingers (each stops just past first contact), test-lifts, then lifts. Ranks with this
    robot's grasp memory; on a miss or slip records why and tries the next one.
    Returns {"arm", "kind", "tcp_z", "height_frac", "approach_deg", "tries", "force_n"}."""
    import math
    import hashlib
    from llm_policy_maker import grasp_memory as GM

    sdk = remember.__self__
    prof = profile()
    ROBOT = prof["id"]
    if prof.get("end_effector") != "dexterous_hand":
        raise RuntimeError(f"this pick_any needs a hand, this robot has {prof.get('end_effector')}")
    writes = bool(sdk.memory_writes)
    key = GM.object_key(name)
    fp = hashlib.sha1(np.round(sdk.env.data.qpos, 5).tobytes() + name.encode() + ROBOT.encode()).hexdigest()[:16]
    rows, n_before = GM.snapshot(fp)
    tag = {"episode": fp, "n_before": n_before, "robot": ROBOT}
    GRASP_N = 0.058      # TCP is this far in front of the palm
    TILT = 10.0          # side grasp: fingertips slope down this much (deg), as in Phase 3a
    BACKOFF = 0.06       # pregrasp distance behind the TCP along the palm normal
    Z_MIN = 0.05         # lowest side-grasp TCP height above the table (forearm, little finger)
    _m = measure(name)  # round ball (round footprint, about as tall as wide): tilt the cage so it does not roll away
    _ball = (_m["length_m"] <= 1.25 * _m["width_m"]
             and abs(_m["height_m"] - _m["width_m"]) <= 0.2 * _m["width_m"])
    TOP_ROLL = 0.30 if _ball else 0.15
    TOP_MAX_H = 0.09     # objects lower than this prefer a top grasp
    TOP_PITCHES = (0.0, 0.35)  # top grasp: fingers pitched down (rad); 0.35 lifts the forearm off the table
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

    def side_R(n, side, roll):
        """[f s n] for a side grasp: n = palm -> object (horizontal). roll 0 is Phase 3a's grip
        (s up for the left hand, down for the right: mirror images), roll 1 turns the hand 180 deg
        about n (the forearm then points the other way). Fingertips slope down by TILT."""
        sgn = (1.0 if side == "left" else -1.0) * (-1.0 if roll else 1.0)
        s0 = np.array([0.0, 0.0, sgn])
        f0 = np.cross(s0, n)
        t = math.radians(-TILT) * sgn
        f = math.cos(t) * f0 + math.sin(t) * s0
        s = -math.sin(t) * f0 + math.cos(t) * s0
        return np.column_stack([f, s, n])

    def top_R(az, roll, pitch=0.0):
        """[f s n] for a top grasp: palm down, fingers along az and pitched down by `pitch` (the
        forearm rises behind, clear of the table), rolled about f by roll (rad)."""
        n = np.array([0.0, 0.0, -1.0])
        f = np.array([math.cos(az), math.sin(az), 0.0])
        s = np.cross(n, f)
        cp, sp = math.cos(pitch), math.sin(pitch)
        f, n = cp * f + sp * n, -sp * f + cp * n
        cr, sr = math.cos(roll), math.sin(roll)
        return np.column_stack([f, cr * s + sr * n, -sr * s + cr * n])

    def quat(R):
        w = math.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if w > 0.05:
            return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = r / 4, (R[j, i] + R[i, j]) / r, (R[k, i] + R[i, k]) / r
        return [(R[k, j] - R[j, k]) / r, *v]

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def face_angles(band):
        """Normals of the footprint's narrowest faces (4 directions)."""
        angs = np.radians(np.arange(0, 180, 5))
        widths = [np.ptp(band[:, :2] @ np.array([math.cos(a), math.sin(a)])) for a in angs]
        a_min = float(angs[int(np.argmin(widths))])
        return [a_min + k * math.pi / 2 for k in range(4)]

    def candidates(P, table_z, bases):
        top_z = float(P[:, 2].max())
        height = max(top_z - table_z, 0.005)
        short = height < TOP_MAX_H
        xy = P[:, :2] - P[:, :2].mean(axis=0)
        thin = min(np.ptp(xy @ np.array([math.cos(a), math.sin(a)])) for a in np.radians(np.arange(0, 180, 10)))
        # thicker than ~2.5 cm: the side grasp parks the thumb back ("wide"), or it starts inside the object
        side_pre = "wide" if thin > 0.024 else "open"
        out = []
        for side, bpos in bases.items():
            others = [np.asarray(b[:2]) for s_, b in bases.items() if s_ != side]
            # ---- top grasps: palm on the top, square to the faces of the top 3 cm
            band = P[P[:, 2] > top_z - 0.03]
            if len(band) >= 8:
                c = (band[:, :2].min(axis=0) + band[:, :2].max(axis=0)) / 2
                to_obj = c - np.asarray(bpos[:2])
                dist = float(np.linalg.norm(to_obj))
                natural = math.atan2(to_obj[1], to_obj[0])
                faces = face_angles(band)
                azs = {round(math.degrees(wrap(a))) for a in faces}
                azs |= {round(math.degrees(wrap(natural + math.radians(k)))) for k in range(-90, 91, 45)}
                for az_d in sorted(azs):
                    az = math.radians(az_d)
                    f2 = np.array([math.cos(az), math.sin(az)])
                    rel = band[:, :2] - c
                    along, across = float(np.ptp(rel @ f2)), float(np.ptp(rel @ np.array([-f2[1], f2[0]])))
                    if along > 0.085 or across > 0.10:
                        continue
                    face = any(abs(wrap(az - a)) < math.radians(3) for a in faces)
                    for pitch in TOP_PITCHES:
                        for roll in (TOP_ROLL, -TOP_ROLL):
                            R = top_R(az, roll, pitch)
                            # palm on the top: the TCP (a point between the curled fingers) is GRASP_N in
                            # front of the palm and 9 cm along the fingers; for a low object it may sit
                            # below the table top (the fingertips then close against the table)
                            z = max(top_z + float(R[2] @ np.array([0.093, 0.0, GRASP_N])), table_z - 0.01)
                            feats = {"width": min(along / 0.09, 1.5), "offset": 0.0,
                                     "angle": abs(wrap(az - natural)) / math.pi, "overlap": 1.0,
                                     "height": 1.0, "taper": 2.0 + pitch}
                            base = ((0.8 if short else -0.6) + (0.5 if face else 0.0) - 1.0 * dist
                                    - 0.3 * abs(wrap(az - natural)) / math.pi - 0.1 * (roll < 0) - 0.3 * pitch)
                            out.append({"kind": "top", "side": side, "tcp": np.array([c[0], c[1], z]),
                                        "R": R, "az": az, "roll": roll, "frac": 1.0, "pitch": pitch,
                                        "pre": "wide", "feats": feats, "base": base})
            # ---- side grasps (Phase 3a) at a few heights
            used = set()
            for frac in (0.6, 0.45, 0.75, 0.3, 0.9):
                z = max(table_z + frac * height, table_z + Z_MIN)
                if z > top_z - 0.008 or round(z, 3) in used:
                    continue
                used.add(round(z, 3))
                frac = (z - table_z) / height
                band = P[np.abs(P[:, 2] - z) < 0.012]
                if len(band) < 8:
                    continue
                c = (band[:, :2].min(axis=0) + band[:, :2].max(axis=0)) / 2
                to_obj = c - np.asarray(bpos[:2])
                dist = float(np.linalg.norm(to_obj))
                natural = math.atan2(to_obj[1], to_obj[0])
                # outward: away from the other hand (its forearm should point there)
                outward = (np.asarray(bpos[:2]) - others[0]) if others else -to_obj
                outward = outward / max(np.linalg.norm(outward), 1e-6)
                # approach directions: every 30 deg around the base -> object bearing, plus square to the
                # footprint's faces (a box is gripped face to face, not across a corner)
                face_daz = {round(math.degrees(wrap(a - natural))) for a in face_angles(band)}
                dazs = set(range(-90, 91, 30)) | face_daz
                for daz in sorted(d_ for d_ in dazs if abs(d_) <= 100):
                    az = natural + math.radians(daz)
                    n = np.array([math.cos(az), math.sin(az), 0.0])
                    rel = band[:, :2] - c
                    near = float(-(rel @ n[:2]).min())        # object surface toward the palm
                    across = float(np.ptp(rel @ np.array([-n[1], n[0]])))
                    if near > GRASP_N - 0.010 or across > 0.11:
                        continue
                    for roll in (0, 1):
                        R = side_R(n, side, roll)
                        out_ok = float(-R[:2, 0] @ outward)    # forearm (behind the fingers) points outward
                        feats = {"width": min(2 * near / 0.09, 1.5), "offset": 0.0, "angle": abs(daz) / 90,
                                 "overlap": 1.0, "height": frac, "taper": float(roll)}
                        base = ((-0.6 if short else 0.8) - 0.8 * abs(daz) / 90 - 1.5 * abs(frac - 0.65)
                                - 1.0 * dist + 0.2 * out_ok + (0.4 if daz in face_daz else 0.0) - 0.2 * roll)
                        out.append({"kind": "side", "side": side, "tcp": np.array([c[0], c[1], z]), "R": R,
                                    "az": az, "roll": roll, "frac": frac, "pre": side_pre,
                                    "feats": feats, "base": base})
        return out

    def plan(c):
        q = quat(c["R"])
        n = c["R"][:, 2]
        grasp = c["tcp"]
        pre = grasp - n * BACKOFF
        p0 = np.array(observe()["tcp"]["pos"])
        q0 = observe()["tcp"]["quat"]
        why = ""
        paths = []
        for clear in (0.22, 0.14, 0.08):
            z_safe = max(pre[2], p0[2]) + clear
            paths.append([{"t": 1.0, "pos": [p0[0], p0[1], z_safe], "quat": q0},
                          {"t": 3.0, "pos": [p0[0], p0[1], z_safe], "quat": q},
                          {"t": 4.2, "pos": [pre[0], pre[1], z_safe], "quat": q},
                          {"t": 5.2, "pos": pre.tolist(), "quat": q},
                          {"t": 6.0, "pos": grasp.tolist(), "quat": q, "allow_object_contact": True}])
        # an arm that cannot reach far above its start (the G1's shoulders are just above the table)
        # goes straight to the pregrasp pose
        paths.append([{"t": 3.0, "pos": pre.tolist(), "quat": q},
                      {"t": 4.0, "pos": grasp.tolist(), "quat": q, "allow_object_contact": True}])
        for path in paths:
            try:
                res = check_collision(path)
                if res["ok"]:
                    return path, ""
                why = res["reason"]
            except Exception as exc:
                why = f"{type(exc).__name__}: {exc}"
        return None, why

    parked = set()
    shape = {"now": None}

    def preshape(p):
        if shape["now"] != p:
            gripper(p)
            shape["now"] = p

    def prepare(side, bases):
        """Make `side` the active hand. Two-armed robots first move the idle hand 20 cm outward and
        10 cm up from home, out of the way (a forearm sticks out ~0.3 m), and bring the active one
        home if it was parked."""
        if side in parked:
            use_arm(side)
            try:
                home()
                parked.discard(side)
            except MotionRefused:
                pass
        for other in bases:
            if other == side or other in parked:
                continue
            out = np.asarray(bases[other][:2]) - np.asarray(bases[side][:2])
            out = out / max(np.linalg.norm(out), 1e-6)
            use_arm(other)
            p = np.array(observe()["tcp"]["pos"])
            q = observe()["tcp"]["quat"]
            for k in (1.0, 0.5):
                try:
                    execute([{"t": 1.5, "pos": (p + np.array([out[0], out[1], 0.5]) * 0.2 * k).tolist(), "quat": q}])
                    parked.add(other)
                    break
                except MotionRefused:
                    continue
        use_arm(side)
        shape["now"] = None

    def retreat(c):
        gripper(c["pre"])
        shape["now"] = c["pre"]
        p = np.array(observe()["tcp"]["pos"])
        q = observe()["tcp"]["quat"]
        back = p - c["R"][:, 2] * BACKOFF + np.array([0, 0, 0.04])
        try:
            execute([{"t": 1.0, "pos": back.tolist(), "quat": q, "allow_object_contact": True}])
        except MotionRefused:
            pass

    def rise(dz, t):
        p = observe()["tcp"]["pos"]
        q = observe()["tcp"]["quat"]
        for frac in (1.0, 0.8, 0.6):
            try:
                execute([{"t": t, "pos": [p[0], p[1], p[2] + dz * frac], "quat": q, "allow_object_contact": True}])
                return dz * frac
            except MotionRefused as exc:
                log(f"  lift refused: {exc}")
                continue
        return 0.0

    tried, failures = [], []
    force = {"side": prof["grip_force_default_n"], "top": prof["grip_force_max_n"]}
    for attempt in range(max_tries):
        if observe()["remaining_s"] < 10.0:
            failures.append("out of sim time")
            break
        obj, P, table_z = perceive()
        if len(P) < 30:
            raise RuntimeError(f"{name}: too few camera points to plan a grasp")
        bases = observe()["arm_bases"]
        cands = candidates(P, table_z, bases)
        for c in cands:
            c["prior"] = GM.prior(key, c["feats"], rows, robot=ROBOT)
            again = any(t["side"] == c["side"] and t["kind"] == c["kind"] and t["roll"] == c["roll"]
                        and t.get("pitch") == c.get("pitch")
                        and abs(t["frac"] - c["frac"]) < 0.1
                        and abs(wrap(t["az"] - c["az"])) < math.radians(20) for t in tried)
            c["score"] = c["base"] + 2.0 * c["prior"] - (10 if again else 0)
        cands.sort(key=lambda c: -c["score"])
        log(f"{len(cands)} candidates from {len(P)} points")
        chosen = None
        sides = []
        for c in cands:
            if c["side"] not in sides:
                sides.append(c["side"])
        for side in sides:
            if tried and observe()["arm"] != side:
                try:
                    home()  # bring the hand that just tried back before switching
                except MotionRefused:
                    pass
            prepare(side, bases)
            for c in [c for c in cands if c["side"] == side][:24]:
                preshape(c["pre"])  # the collision check sees the fingers as they will be
                path, why = plan(c)
                if path is None:
                    log(f"  refused ({c['side']} {c['kind']}, {math.degrees(c['az']):.0f} deg, roll {c['roll']:.2f}, "
                        f"h {c['frac']:.2f}): {why}")
                    continue
                chosen, c["path"] = c, path
                break
            if chosen is not None:
                break
        if chosen is None:
            break
        c = chosen
        tried.append(c)
        f_n = force[c["kind"]]
        log(f"try {attempt + 1}: {c['side']} hand, {c['kind']} grasp, approach {math.degrees(c['az']):.0f} deg, "
            f"roll {c['roll']:.2f}, height {c['frac']:.2f}, prior={c['prior']:+.2f}")
        z_before = obj["centroid"][2]
        execute(c["path"])
        gripper("close", force=f_n)
        shape["now"] = None
        hold(0.4)
        log(f"  closed: grasped {observe()['grasped']}")
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "missed", "closed on nothing", writes=writes, extra={"force_n": f_n, **tag})
            failures.append("missed")
            retreat(c)
            continue
        got = rise(0.03, 1.5)
        hold(0.3)
        now = next((o for o in objects() if o.get("name") == name), None)
        rose = (now["centroid"][2] - z_before) if now else 0.0
        log(f"  test lift: TCP up {got * 1000:.0f} mm, object up {rose * 1000:.0f} mm, grasped {observe()['grasped']}")
        if not observe()["grasped"] or rose < 0.005:  # a hand settles into its grip: some slide is normal
            GM.record(key, c["feats"], "slipped", "slipped on the test lift", writes=writes,
                      extra={"force_n": f_n, **tag})
            failures.append("slipped")
            force[c["kind"]] = min(prof["grip_force_max_n"], f_n * 2)
            retreat(c)
            continue
        rise(lift - 0.03, 2.5)
        hold(hold_s)
        if not observe()["grasped"]:
            GM.record(key, c["feats"], "dropped", "fell out while lifted", writes=writes, extra={"force_n": f_n, **tag})
            failures.append("dropped")
            force[c["kind"]] = min(prof["grip_force_max_n"], f_n * 2)
            gripper(c["pre"])
            shape["now"] = c["pre"]
            hold(0.8)
            continue
        GM.record(key, c["feats"], "success", "", writes=writes, extra={"force_n": f_n, **tag})
        return {"arm": c["side"], "kind": c["kind"], "tcp_z": float(c["tcp"][2]), "height_frac": c["frac"],
                "approach_deg": round(math.degrees(c["az"]), 1), "tries": attempt + 1, "force_n": f_n}
    why = ", ".join(failures) if failures else "no reachable candidate passed the collision check"
    raise RuntimeError(f"could not pick up {name} after {len(tried)} tries ({why})")
