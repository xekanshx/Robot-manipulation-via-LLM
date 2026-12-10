def place_at(name, xy, carry=0.10):
    """Pick an object with pick_up, carry it to world (x, y) on the table, set it down upright and release."""
    grasp = pick_up(name, lift=carry, hold_s=0.3)
    ox, oy = grasp["offset"]
    q = observe()["tcp"]["quat"]
    above = observe()["tcp"]["pos"][2]
    execute([{"t": 4.0, "pos": [xy[0] - ox, xy[1] - oy, above], "quat": q, "allow_object_contact": True}])
    hold(0.5)  # let the carried object stop swinging
    # Lower to just above the grasp height (the object's bottom ~4 mm over the table).
    p = observe()["tcp"]["pos"]
    execute([{"t": 3.0, "pos": [p[0], p[1], grasp["tcp_z"] + 0.004], "quat": q, "allow_object_contact": True}])
    gripper("open")
    hold(0.3)
    p = observe()["tcp"]["pos"]
    execute([{"t": 2.0, "pos": [p[0], p[1], p[2] + 0.12], "quat": q, "allow_object_contact": True}])
    hold(1.0)
    final = next(o for o in objects() if o.get("name") == name)
    return [round(v, 4) for v in final["centroid"]]
