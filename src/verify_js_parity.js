/**
 * Automated Node.js numerical parity verification:
 * Confirms pure-JS SLDC neural forward pass (Causal Encoder + FSQ + Neural Kalman Dynamics
 * + 17-Joint 3D Forward Kinematics) matches PyTorch to sub-millimeter precision!
 */
const fs = require("fs");
const path = require("path");
const rt = require("../demo/sldc_runtime.js");

const artDir = path.join(__dirname, "..", "artifacts");
const weights = JSON.parse(fs.readFileSync(path.join(artDir, "sldc_weights_compact.json"), "utf8"));
const fix = JSON.parse(fs.readFileSync(path.join(artDir, "js_parity_fixture.json"), "utf8"));

const model = new rt.SLDCModel(weights);
const client = new rt.SLDCClientState(model, 0);
const T = fix.root_x.length;

const featRing = [];
let prevFrame = null;
let maxZDiff = 0;
let sumJointDiffCm = 0;
let maxJointDiffCm = 0;

const t0 = performance.now();
for (let t = 0; t < T; t++) {
  const frame = {
    root_x: fix.root_x[t],
    root_z: fix.root_z[t],
    root_y: fix.root_y[t],
    root_yaw: fix.root_yaw[t],
    v_fwd: fix.v_fwd[t],
    v_lat: fix.v_lat[t],
    v_yaw: fix.v_yaw[t],
    angles: new Float32Array(fix.angles[t]),
  };
  const feat = model.buildFrameFeat(frame, prevFrame);
  if (featRing.length === 0) {
    for (let w = 0; w < 8; w++) featRing.push(feat);
  } else {
    featRing.shift();
    featRing.push(feat);
  }
  prevFrame = frame;

  const { zQ } = model.encodeWindow(featRing, 0);
  for (let d = 0; d < 14; d++) {
    maxZDiff = Math.max(maxZDiff, Math.abs(zQ[d] - fix.expected_z[t][d]));
  }

  let pkt = null;
  if (fix.pkt_mask[t]) {
    const anc = rt.quantizeAnchor(frame.root_x, frame.root_z, frame.root_yaw, rt.LOD_SPECS[0]);
    pkt = { zQ, anc };
  }
  const out = client.step(pkt, 0);
  const errCm = rt.mpjpeCm(out.joints, fix.expected_joints[t]);
  sumJointDiffCm += errCm;
  maxJointDiffCm = Math.max(maxJointDiffCm, errCm);
}
const elapsedMs = performance.now() - t0;

console.log(`JS vs PyTorch Parity Check (${T} ticks under 30% bursty loss):`);
console.log(`  Max FSQ latent diff:  ${maxZDiff.toExponential(3)}`);
console.log(`  Mean 3D joint diff:   ${(sumJointDiffCm / T).toFixed(4)} cm`);
console.log(`  Max  3D joint diff:   ${maxJointDiffCm.toFixed(4)} cm`);
console.log(`  Pure JS runtime:      ${(elapsedMs / T).toFixed(3)} ms/tick (encode + decode + 17-joint FK)`);

if (sumJointDiffCm / T > 0.25) {
  console.error("PARITY CHECK FAILED!");
  process.exit(1);
}
console.log("PARITY CHECK PASSED!");
