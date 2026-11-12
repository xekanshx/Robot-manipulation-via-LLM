// Port of wt-annotation-frontend's components/dooms/SimViewer.tsx geometryFor()
// + per-body pose application. Same wire format (server/scene_export.py),
// same geom-type -> three.js primitive mapping, same (nbody,7) xyz+wxyz pose layout.
import * as THREE from "three";

function b64(s) {
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}

function geometryFor(g, meshes, cache) {
  const [sx = 0, sy = 0, sz = 0] = g.size;
  switch (g.type) {
    case "plane":
      return new THREE.PlaneGeometry(2 * Math.min(sx || 3, 6), 2 * Math.min(sy || 3, 6));
    case "box":
      return new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz);
    case "cylinder": {
      const c = new THREE.CylinderGeometry(sx, sx, 2 * sy, 40);
      c.rotateX(Math.PI / 2);
      return c;
    }
    case "sphere":
      return new THREE.SphereGeometry(sx, 24, 16);
    case "capsule": {
      const c = new THREE.CapsuleGeometry(sx, 2 * sy, 8, 24);
      c.rotateX(Math.PI / 2); // MuJoCo capsules are z-aligned
      return c;
    }
    case "ellipsoid": {
      const e = new THREE.SphereGeometry(1, 24, 16);
      e.scale(sx, sy, sz);
      return e;
    }
    case "mesh": {
      if (g.mesh === undefined) return null;
      const hit = cache.get(g.mesh);
      if (hit) return hit;
      const m = meshes[String(g.mesh)];
      if (!m) return null;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(b64(m.v).buffer), 3));
      const idxBuf = b64(m.f).buffer;
      geo.setIndex(new THREE.BufferAttribute(m.f32 ? new Uint32Array(idxBuf) : new Uint16Array(idxBuf), 1));
      geo.computeVertexNormals();
      cache.set(g.mesh, geo);
      return geo;
    }
    default:
      return null;
  }
}

/** Build a THREE.Group per body, with every geom parented under its body group. Returns the body groups array. */
export function buildBodies(scene, sceneData) {
  const world = new THREE.Group();
  const bodies = Array.from({ length: sceneData.nbody }, () => new THREE.Group());
  for (const b of bodies) world.add(b);
  scene.add(world);

  const cache = new Map();
  for (const g of sceneData.geoms) {
    const geo = geometryFor(g, sceneData.meshes, cache);
    if (!geo) continue;
    const [r = 0.5, gg = 0.5, bch = 0.5, a = 1] = g.rgba;
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(r, gg, bch),
      roughness: g.type === "mesh" ? 0.45 : 0.75,
      metalness: g.type === "mesh" ? 0.08 : 0,
      transparent: a < 1,
      opacity: a,
      side: g.type === "plane" ? THREE.DoubleSide : THREE.FrontSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(g.pos[0], g.pos[1], g.pos[2]);
    mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    mesh.castShadow = g.type !== "plane";
    mesh.receiveShadow = true;
    bodies[g.body]?.add(mesh);
  }

  applyPose(bodies, sceneData.poses.flat());
  return { world, bodies };
}

/** flatPose: Float32Array|number[] of length nbody*7 (x y z qw qx qy qz per body). */
export function applyPose(bodies, flatPose) {
  for (let i = 0; i < bodies.length; i++) {
    const o = 7 * i;
    if (o + 6 >= flatPose.length) break;
    bodies[i].position.set(flatPose[o], flatPose[o + 1], flatPose[o + 2]);
    bodies[i].quaternion.set(flatPose[o + 4], flatPose[o + 5], flatPose[o + 6], flatPose[o + 3]);
  }
}
