/**
 * LatentSync (SLDC) Pure-JS Real-Time Neural Codec + 3D Articulated Simulator Runtime.
 * Runs exact PyTorch-exported weights (Server Causal Semantic Encoder + FSQ Wire Bit-Packer
 * + Client Neural Kalman Dynamics Decoder + 17-Joint 3D Forward Kinematics) at 60 FPS in browser/Node.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.SLDCRuntime = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DT = 1.0 / 30.0;
  const NUM_JOINTS = 17;
  const NUM_ANGLES = 20;
  const STAND_HEIGHT = 0.91;

  const BEHAVIOR_NAMES = [
    "IDLE_GUARD",
    "SPRINT_CURVE",
    "STRAFE_ORBIT",
    "JUMP_VAULT",
    "MELEE_STRIKE",
    "DODGE_ROLL",
    "CROUCH_REACH",
  ];

  const BONE_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [2, 5], [5, 6], [6, 7],
    [2, 8], [8, 9], [9, 10],
    [0, 11], [11, 12], [12, 13],
    [0, 14], [14, 15], [15, 16],
  ];

  const BONE = {
    spine: 0.22, chest: 0.24, neck: 0.14, head: 0.16,
    shoulder_x: 0.21, shoulder_y: 0.04, upper_arm: 0.29, forearm: 0.27,
    hip_x: 0.11, hip_y: -0.04, thigh: 0.44, shin: 0.43,
  };

  const ANGLE_CENTER = new Float32Array([
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
    0.0, 0.15, 1.15,
    0.0, -0.15, 1.15,
    0.0, 0.0, 1.15,
    0.0, 0.0, 1.15,
    0.0,
  ]);

  const ANGLE_SCALE = new Float32Array([
    1.6, 0.75, 1.1, 1.2, 0.65,
    1.1, 0.75,
    2.4, 1.4, 1.15,
    2.4, 1.4, 1.15,
    1.7, 0.75, 1.15,
    1.7, 0.75, 1.15,
    0.75,
  ]);

  const LOD_SPECS = [
    { lod: 0, name: "LOD0-Hero", activeDims: 14, bitsPerDim: 4, xBits: 14, zBits: 14, yawBits: 10, bytes: 12 },
    { lod: 1, name: "LOD1-Mid",  activeDims: 10, bitsPerDim: 3, xBits: 13, zBits: 13, yawBits: 8,  bytes: 8  },
    { lod: 2, name: "LOD2-Far",  activeDims: 4,  bitsPerDim: 3, xBits: 10, zBits: 10, yawBits: 8,  bytes: 5  },
  ];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function wrapAngle(a) {
    return Math.atan2(Math.sin(a), Math.cos(a));
  }

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function silu(x) {
    return x / (1.0 + Math.exp(-x));
  }

  // Deterministic PRNG (Mulberry32)
  function makeRng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    };
  }

  // =========================================================================
  // Exact 3D Forward Kinematics (matches sim_world.py bit-for-bit)
  // =========================================================================
  function rotX(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [1, 0, 0, 0, c, -s, 0, s, c];
  }
  function rotY(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [c, 0, s, 0, 1, 0, -s, 0, c];
  }
  function rotZ(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [c, -s, 0, s, c, 0, 0, 0, 1];
  }
  function mul3(A, B) {
    return [
      A[0]*B[0] + A[1]*B[3] + A[2]*B[6], A[0]*B[1] + A[1]*B[4] + A[2]*B[7], A[0]*B[2] + A[1]*B[5] + A[2]*B[8],
      A[3]*B[0] + A[4]*B[3] + A[5]*B[6], A[3]*B[1] + A[4]*B[4] + A[5]*B[7], A[3]*B[2] + A[4]*B[5] + A[5]*B[8],
      A[6]*B[0] + A[7]*B[3] + A[8]*B[6], A[6]*B[1] + A[7]*B[4] + A[8]*B[7], A[6]*B[2] + A[7]*B[5] + A[8]*B[8],
    ];
  }
  function addRotVec(p, R, vx, vy, vz) {
    return [
      p[0] + R[0]*vx + R[1]*vy + R[2]*vz,
      p[1] + R[3]*vx + R[4]*vy + R[5]*vz,
      p[2] + R[6]*vx + R[7]*vy + R[8]*vz,
    ];
  }

  function forwardKinematics(rx, rz, ry, ryaw, a) {
    const pPelvis = [rx, ry, rz];
    const Rpelvis = mul3(mul3(rotY(ryaw), rotZ(a[1])), rotX(a[0]));

    const Rspine = mul3(mul3(mul3(Rpelvis, rotY(a[3])), rotZ(a[4])), rotX(a[2]));
    const pSpine = addRotVec(pPelvis, Rpelvis, 0, BONE.spine, 0);

    const Rchest = mul3(Rspine, rotX(a[19]));
    const pChest = addRotVec(pSpine, Rspine, 0, BONE.chest, 0);

    const Rneck = mul3(mul3(Rchest, rotY(a[5])), rotX(a[6]));
    const pNeck = addRotVec(pChest, Rchest, 0, BONE.neck, 0);
    const pHead = addRotVec(pNeck, Rneck, 0, BONE.head, 0);

    // Left arm
    const pLSh = addRotVec(pChest, Rchest, BONE.shoulder_x, BONE.shoulder_y, 0);
    const RlUA = mul3(mul3(Rchest, rotZ(a[8])), rotX(-a[7]));
    const pLEl = addRotVec(pLSh, RlUA, 0, -BONE.upper_arm, 0);
    const RlFA = mul3(RlUA, rotX(-a[9]));
    const pLWr = addRotVec(pLEl, RlFA, 0, -BONE.forearm, 0);

    // Right arm
    const pRSh = addRotVec(pChest, Rchest, -BONE.shoulder_x, BONE.shoulder_y, 0);
    const RrUA = mul3(mul3(Rchest, rotZ(a[11])), rotX(-a[10]));
    const pREl = addRotVec(pRSh, RrUA, 0, -BONE.upper_arm, 0);
    const RrFA = mul3(RrUA, rotX(-a[12]));
    const pRWr = addRotVec(pREl, RrFA, 0, -BONE.forearm, 0);

    // Left leg
    const pLHip = addRotVec(pPelvis, Rpelvis, BONE.hip_x, BONE.hip_y, 0);
    const RlTh = mul3(mul3(Rpelvis, rotZ(a[14])), rotX(-a[13]));
    const pLKn = addRotVec(pLHip, RlTh, 0, -BONE.thigh, 0);
    const RlShn = mul3(RlTh, rotX(a[15]));
    const pLAn = addRotVec(pLKn, RlShn, 0, -BONE.shin, 0);

    // Right leg
    const pRHip = addRotVec(pPelvis, Rpelvis, -BONE.hip_x, BONE.hip_y, 0);
    const RrTh = mul3(mul3(Rpelvis, rotZ(a[17])), rotX(-a[16]));
    const pRKn = addRotVec(pRHip, RrTh, 0, -BONE.thigh, 0);
    const RrShn = mul3(RrTh, rotX(a[18]));
    const pRAn = addRotVec(pRKn, RrShn, 0, -BONE.shin, 0);

    return [
      pPelvis, pSpine, pChest, pNeck, pHead,
      pLSh, pLEl, pLWr, pRSh, pREl, pRWr,
      pLHip, pLKn, pLAn, pRHip, pRKn, pRAn,
    ];
  }

  function mpjpeCm(jA, jB) {
    let sum = 0;
    for (let k = 0; k < NUM_JOINTS; k++) {
      const dx = jA[k][0] - jB[k][0];
      const dy = jA[k][1] - jB[k][1];
      const dz = jA[k][2] - jB[k][2];
      sum += Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    return (sum / NUM_JOINTS) * 100.0;
  }

  // =========================================================================
  // Base64 Weight Decoding & Fast TypedArray Neural Ops
  // =========================================================================
  function b64ToBytes(b64) {
    if (typeof Buffer !== "undefined") {
      const buf = Buffer.from(b64, "base64");
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function unpackWeights(packedDict) {
    const W = {};
    for (const key in packedDict) {
      const info = packedDict[key];
      const bytes = b64ToBytes(info.data);
      let arr;
      if (info.dtype === "i8") {
        const i8 = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        arr = new Float32Array(i8.length);
        const s = info.scale;
        for (let i = 0; i < i8.length; i++) arr[i] = i8[i] * s;
      } else {
        const copy = new Uint8Array(bytes.length);
        copy.set(bytes);
        arr = new Float32Array(copy.buffer);
      }
      W[key] = { data: arr, shape: info.shape };
    }
    return W;
  }

  function linear(x, wObj, bObj) {
    const outDim = wObj.shape[0];
    const inDim = wObj.shape[1];
    const w = wObj.data;
    const b = bObj.data;
    const y = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let s = b[o];
      const row = o * inDim;
      for (let i = 0; i < inDim; i++) s += w[row + i] * x[i];
      y[o] = s;
    }
    return y;
  }

  function layerNorm(x, wObj, bObj) {
    const D = x.length;
    let mean = 0;
    for (let i = 0; i < D; i++) mean += x[i];
    mean /= D;
    let v = 0;
    for (let i = 0; i < D; i++) {
      const d = x[i] - mean;
      v += d * d;
    }
    const invStd = 1.0 / Math.sqrt(v / D + 1e-5);
    const w = wObj.data, b = bObj.data;
    const y = new Float32Array(D);
    for (let i = 0; i < D; i++) y[i] = (x[i] - mean) * invStd * w[i] + b[i];
    return y;
  }

  function applySilu(x) {
    for (let i = 0; i < x.length; i++) x[i] = silu(x[i]);
    return x;
  }

  function gruCell(x, h, Wih, Whh, bih, bhh) {
    const H = h.length;
    const gi = linear(x, Wih, bih);
    const gh = linear(h, Whh, bhh);
    const hNew = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      const r = sigmoid(gi[i] + gh[i]);
      const z = sigmoid(gi[H + i] + gh[H + i]);
      const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
      hNew[i] = (1.0 - z) * n + z * h[i];
    }
    return hNew;
  }

  // =========================================================================
  // Anchor & FSQ Wire Quantization + Exact Bit-Level Hex Packet Packer
  // =========================================================================
  function quantizeUniform(val, vmin, vmax, bits) {
    const levels = (1 << bits) - 1;
    const u = clamp((val - vmin) / (vmax - vmin), 0.0, 1.0);
    const q = Math.round(u * levels);
    return { q, val: vmin + (q / levels) * (vmax - vmin) };
  }

  function quantizeAnchor(x, z, yaw, spec) {
    const half = 50.0;
    const qx = quantizeUniform(x, -half, half, spec.xBits);
    const qz = quantizeUniform(z, -half, half, spec.zBits);
    const ly = 1 << spec.yawBits;
    const u = ((((yaw + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) / (2 * Math.PI);
    const qy = Math.floor(u * ly + 0.5) % ly;
    const yVal = (qy / ly) * (2 * Math.PI) - Math.PI;
    return { x: qx.val, z: qz.val, yaw: yVal, qx: qx.q, qz: qz.q, qy };
  }

  function packPacketBytes(anc, zInts, lod) {
    const spec = LOD_SPECS[lod];
    const bits = [];
    function pushBits(val, n) {
      for (let i = n - 1; i >= 0; i--) bits.push((val >>> i) & 1);
    }
    if (lod === 0) pushBits(lod, 2);
    pushBits(anc.qx, spec.xBits);
    pushBits(anc.qz, spec.zBits);
    pushBits(anc.qy, spec.yawBits);
    for (let d = 0; d < spec.activeDims; d++) pushBits(zInts[d], spec.bitsPerDim);
    const bytes = [];
    for (let i = 0; i < bits.length; i += 8) {
      let b = 0;
      for (let j = 0; j < 8 && i + j < bits.length; j++) b = (b << 1) | bits[i + j];
      bytes.push(b);
    }
    return bytes;
  }

  // =========================================================================
  // SLDC Neural Model Instance (Server Encoder + Client Dynamics Decoder)
  // =========================================================================
  class SLDCModel {
    constructor(exportedJson) {
      this.W = unpackWeights(exportedJson.weights);
      this.H = exportedJson.meta.hidden_dim || 96;
    }

    buildFrameFeat(cur, prev) {
      const f = new Float32Array(28);
      const dvf = prev ? (cur.v_fwd - prev.v_fwd) / DT : 0.0;
      const dvyaw = prev ? (cur.v_yaw - prev.v_yaw) / DT : 0.0;
      const dy = prev ? (cur.root_y - prev.root_y) / DT : 0.0;
      let angVel = 0.0;
      if (prev) {
        for (let k = 0; k < NUM_ANGLES; k++) angVel += Math.abs(cur.angles[k] - prev.angles[k]);
        angVel = (angVel / NUM_ANGLES) / DT;
      }
      f[0] = clamp(cur.v_fwd / 6.0, -2.0, 2.0);
      f[1] = clamp(cur.v_lat / 6.0, -2.0, 2.0);
      f[2] = clamp(cur.v_yaw / 2.5, -2.5, 2.5);
      f[3] = clamp(dvf / 12.0, -2.5, 2.5);
      f[4] = clamp(dvyaw / 6.0, -2.5, 2.5);
      f[5] = clamp((cur.root_y - STAND_HEIGHT) / 1.0, -1.5, 2.5);
      f[6] = clamp(dy / 4.5, -2.5, 2.5);
      f[7] = clamp(angVel / 4.0, 0.0, 3.0);
      for (let k = 0; k < NUM_ANGLES; k++) {
        f[8 + k] = (cur.angles[k] - ANGLE_CENTER[k]) / ANGLE_SCALE[k];
      }
      return f;
    }

    encodeWindow(featRing8, lod) {
      const spec = LOD_SPECS[lod];
      const flat = new Float32Array(8 * 28);
      for (let w = 0; w < 8; w++) flat.set(featRing8[w], w * 28);
      let h = applySilu(layerNorm(linear(flat, this.W["enc_fc1.weight"], this.W["enc_fc1.bias"]), this.W["enc_ln1.weight"], this.W["enc_ln1.bias"]));
      h = applySilu(layerNorm(linear(h, this.W["enc_fc2.weight"], this.W["enc_fc2.bias"]), this.W["enc_ln2.weight"], this.W["enc_ln2.bias"]));
      const zRaw = linear(h, this.W["enc_out.weight"], this.W["enc_out.bias"]);

      const zQ = new Float32Array(14);
      const zInts = new Int32Array(14);
      const levels = (1 << spec.bitsPerDim) - 1;
      for (let d = 0; d < 14; d++) {
        if (d < spec.activeDims) {
          const zc = Math.tanh(zRaw[d]);
          const qInt = Math.round(((zc + 1.0) * 0.5) * levels);
          zInts[d] = qInt;
          zQ[d] = (qInt / levels) * 2.0 - 1.0;
        } else {
          zInts[d] = 0;
          zQ[d] = 0.0;
        }
      }
      return { zQ, zInts };
    }

    initHidden(zQ, lod) {
      const inp = new Float32Array(17);
      inp.set(zQ, 0);
      inp[14 + lod] = 1.0;
      const h1 = applySilu(linear(inp, this.W["init_h_fc1.weight"], this.W["init_h_fc1.bias"]));
      const h2 = linear(h1, this.W["init_h_fc2.weight"], this.W["init_h_fc2.bias"]);
      for (let i = 0; i < h2.length; i++) h2[i] = Math.tanh(h2[i]);
      return h2;
    }

    stepPrior(h, zCached, lod, ageNorm) {
      const inp = new Float32Array(18);
      inp.set(zCached, 0);
      inp[14 + lod] = 1.0;
      inp[17] = ageNorm;
      const hPred = gruCell(
        inp, h,
        this.W["dyn_gru.weight_ih"], this.W["dyn_gru.weight_hh"],
        this.W["dyn_gru.bias_ih"], this.W["dyn_gru.bias_hh"]
      );
      const vu = applySilu(linear(hPred, this.W["vel_fc1.weight"], this.W["vel_fc1.bias"]));
      const vo = linear(vu, this.W["vel_out.weight"], this.W["vel_out.bias"]);
      return {
        hPred,
        v_fwd: 7.5 * Math.tanh(vo[0] / 4.0),
        v_lat: 6.0 * Math.tanh(vo[1] / 4.0),
        v_yaw: 3.2 * Math.tanh(vo[2] / 2.0),
      };
    }

    assimilate(hPred, zPkt, lod, ageNorm) {
      const inp = new Float32Array(this.H + 18);
      inp.set(hPred, 0);
      inp.set(zPkt, this.H);
      inp[this.H + 14 + lod] = 1.0;
      inp[this.H + 17] = ageNorm;
      const u = applySilu(linear(inp, this.W["assim_fc1.weight"], this.W["assim_fc1.bias"]));
      const dh = linear(u, this.W["assim_delta.weight"], this.W["assim_delta.bias"]);
      const g = linear(u, this.W["assim_gate.weight"], this.W["assim_gate.bias"]);
      const hNew = new Float32Array(this.H);
      for (let i = 0; i < this.H; i++) {
        const gi = sigmoid(g[i]);
        hNew[i] = hPred[i] + gi * (Math.tanh(dh[i]) - hPred[i]);
      }
      return hNew;
    }

    decodePose(h) {
      const p = applySilu(linear(h, this.W["pose_fc1.weight"], this.W["pose_fc1.bias"]));
      const out = linear(p, this.W["pose_out.weight"], this.W["pose_out.bias"]);
      const yRoot = STAND_HEIGHT + 1.65 * Math.tanh(out[0]);
      const angles = new Float32Array(NUM_ANGLES);
      for (let k = 0; k < NUM_ANGLES; k++) {
        angles[k] = ANGLE_CENTER[k] + ANGLE_SCALE[k] * Math.tanh(out[1 + k]);
      }
      return { root_y: yRoot, angles };
    }
  }

  // =========================================================================
  // Stateful Client Decoder for Live Streaming (SLDC + Baselines)
  // =========================================================================
  class SLDCClientState {
    constructor(model, lod = 0) {
      this.model = model;
      this.lod = lod;
      this.initialized = false;
      this.h = null;
      this.zCached = new Float32Array(14);
      this.xSim = 0; this.zSim = 0; this.yawSim = 0;
      this.visEx = 0; this.visEz = 0; this.visEyaw = 0;
      this.ticksSince = 0;
      this.errDecay = 0.62;
    }

    step(packet, lodOverride) {
      const lod = lodOverride !== undefined ? lodOverride : this.lod;
      this.lod = lod;
      if (!this.initialized) {
        this.zCached.set(packet.zQ);
        this.h = this.model.initHidden(this.zCached, lod);
        this.xSim = packet.anc.x;
        this.zSim = packet.anc.z;
        this.yawSim = packet.anc.yaw;
        this.visEx = 0; this.visEz = 0; this.visEyaw = 0;
        this.ticksSince = 0;
        this.initialized = true;
        const pose = this.model.decodePose(this.h);
        return {
          root_x: this.xSim, root_z: this.zSim, root_y: pose.root_y, root_yaw: this.yawSim,
          angles: pose.angles,
          joints: forwardKinematics(this.xSim, this.zSim, pose.root_y, this.yawSim, pose.angles),
        };
      }

      // 1. PREDICT (Prior)
      this.ticksSince += 1;
      const ageNorm = clamp(this.ticksSince / 30.0, 0.0, 2.0);
      const pr = this.model.stepPrior(this.h, this.zCached, lod, ageNorm);
      const yawPred = wrapAngle(this.yawSim + pr.v_yaw * DT);
      const sy = Math.sin(yawPred), cy = Math.cos(yawPred);
      const xPred = this.xSim + (pr.v_fwd * sy + pr.v_lat * cy) * DT;
      const zPred = this.zSim + (pr.v_fwd * cy - pr.v_lat * sy) * DT;

      const xVisPre = xPred + this.visEx * this.errDecay;
      const zVisPre = zPred + this.visEz * this.errDecay;
      const yawVisPre = wrapAngle(yawPred + this.visEyaw * this.errDecay);

      // 2. UPDATE (Posterior)
      if (packet) {
        this.h = this.model.assimilate(pr.hPred, packet.zQ, lod, ageNorm);
        this.zCached.set(packet.zQ);
        this.ticksSince = 0;
        this.xSim = packet.anc.x;
        this.zSim = packet.anc.z;
        this.yawSim = packet.anc.yaw;

        const nex = xVisPre - this.xSim;
        const nez = zVisPre - this.zSim;
        const ney = wrapAngle(yawVisPre - this.yawSim);
        const emag = Math.sqrt(nex * nex + nez * nez + 1e-8);
        const bk = 0.72 * clamp((emag - 0.04) / 0.25, 0.0, 1.0);
        const yk = 0.72 * clamp((Math.abs(ney) - 0.08) / 0.35, 0.0, 1.0);
        this.visEx = nex * bk;
        this.visEz = nez * bk;
        this.visEyaw = ney * yk;
      } else {
        this.h = pr.hPred;
        this.xSim = xPred;
        this.zSim = zPred;
        this.yawSim = yawPred;
        this.visEx *= this.errDecay;
        this.visEz *= this.errDecay;
        this.visEyaw *= this.errDecay;
      }

      const xVis = this.xSim + this.visEx;
      const zVis = this.zSim + this.visEz;
      const yawVis = wrapAngle(this.yawSim + this.visEyaw);
      const pose = this.model.decodePose(this.h);
      return {
        root_x: xVis, root_z: zVis, root_y: pose.root_y, root_yaw: yawVis,
        angles: pose.angles,
        joints: forwardKinematics(xVis, zVis, pose.root_y, yawVis, pose.angles),
      };
    }
  }

  class BaselineClientState {
    constructor(mode = "linear_dr") {
      // mode: 'raw_zoh' | 'linear_dr' | 'curvilinear_dr'
      this.mode = mode;
      this.initialized = false;
      this.xSim = 0; this.zSim = 0; this.ySim = STAND_HEIGHT; this.yawSim = 0;
      this.visEx = 0; this.visEz = 0; this.visEyaw = 0;
      this.vxW = 0; this.vzW = 0; this.vf = 0; this.vl = 0; this.vy = 0; this.vyaw = 0;
      this.yVis = STAND_HEIGHT;
      this.angles = new Float32Array(NUM_ANGLES);
      this.angTgt = new Float32Array(NUM_ANGLES);
      this.lastJoints = null;
      this.prevY = STAND_HEIGHT;
    }

    step(gtFrame, arrived) {
      const vyTrue = this.initialized ? (gtFrame.root_y - this.prevY) / DT : 0.0;
      this.prevY = gtFrame.root_y;

      if (!this.initialized) {
        this.initialized = true;
        this.xSim = gtFrame.root_x; this.zSim = gtFrame.root_z;
        this.ySim = gtFrame.root_y; this.yawSim = gtFrame.root_yaw;
        this.yVis = gtFrame.root_y;
        this.angles.set(gtFrame.angles);
        this.angTgt.set(gtFrame.angles);
        const s = Math.sin(this.yawSim), c = Math.cos(this.yawSim);
        this.vf = gtFrame.v_fwd; this.vl = gtFrame.v_lat; this.vyaw = gtFrame.v_yaw; this.vy = 0;
        this.vxW = this.vf * s + this.vl * c;
        this.vzW = this.vf * c - this.vl * s;
        this.lastJoints = gtFrame.joints;
        return {
          root_x: this.xSim, root_z: this.zSim, root_y: this.ySim, root_yaw: this.yawSim,
          angles: new Float32Array(this.angles), joints: gtFrame.joints,
        };
      }

      if (this.mode === "raw_zoh") {
        if (arrived) {
          this.xSim = gtFrame.root_x; this.zSim = gtFrame.root_z;
          this.ySim = gtFrame.root_y; this.yawSim = gtFrame.root_yaw;
          this.angles.set(gtFrame.angles);
          this.lastJoints = gtFrame.joints;
        }
        return {
          root_x: this.xSim, root_z: this.zSim, root_y: this.ySim, root_yaw: this.yawSim,
          angles: new Float32Array(this.angles), joints: this.lastJoints,
        };
      }

      const errDecay = 0.62;
      const yawPred = wrapAngle(this.yawSim + this.vyaw * DT);
      let xPred, zPred, yPred;
      if (this.mode === "curvilinear_dr") {
        const sp = Math.sin(yawPred), cp = Math.cos(yawPred);
        xPred = this.xSim + (this.vf * sp + this.vl * cp) * DT;
        zPred = this.zSim + (this.vf * cp - this.vl * sp) * DT;
        const airborne = this.ySim > STAND_HEIGHT + 0.05 || this.vy > 0.4;
        this.vy = airborne ? this.vy - 9.81 * DT : 0.0;
        yPred = airborne ? Math.max(STAND_HEIGHT - 0.15, this.ySim + this.vy * DT) : this.ySim;
      } else {
        xPred = this.xSim + this.vxW * DT;
        zPred = this.zSim + this.vzW * DT;
        yPred = clamp(this.ySim + this.vy * DT * 0.5, 0.40, 2.50);
      }

      const xVisPre = xPred + this.visEx * errDecay;
      const zVisPre = zPred + this.visEz * errDecay;
      const yawVisPre = wrapAngle(yawPred + this.visEyaw * errDecay);

      if (arrived) {
        this.xSim = gtFrame.root_x; this.zSim = gtFrame.root_z;
        this.ySim = gtFrame.root_y; this.yawSim = gtFrame.root_yaw;
        const nex = xVisPre - this.xSim;
        const nez = zVisPre - this.zSim;
        const ney = wrapAngle(yawVisPre - this.yawSim);
        const em = Math.sqrt(nex * nex + nez * nez + 1e-8);
        const bk = 0.72 * clamp((em - 0.04) / 0.25, 0.0, 1.0);
        const yk = 0.72 * clamp((Math.abs(ney) - 0.08) / 0.35, 0.0, 1.0);
        this.visEx = nex * bk; this.visEz = nez * bk; this.visEyaw = ney * yk;

        const st = Math.sin(this.yawSim), ct = Math.cos(this.yawSim);
        this.vf = gtFrame.v_fwd; this.vl = gtFrame.v_lat; this.vyaw = gtFrame.v_yaw; this.vy = vyTrue;
        this.vxW = this.vf * st + this.vl * ct;
        this.vzW = this.vf * ct - this.vl * st;
        this.angTgt.set(gtFrame.angles);
      } else {
        this.xSim = xPred; this.zSim = zPred; this.ySim = yPred; this.yawSim = yawPred;
        this.visEx *= errDecay; this.visEz *= errDecay; this.visEyaw *= errDecay;
      }

      this.yVis += 0.55 * (this.ySim - this.yVis);
      for (let k = 0; k < NUM_ANGLES; k++) this.angles[k] += 0.55 * (this.angTgt[k] - this.angles[k]);
      const xv = this.xSim + this.visEx;
      const zv = this.zSim + this.visEz;
      const yv = wrapAngle(this.yawSim + this.visEyaw);
      return {
        root_x: xv, root_z: zv, root_y: this.yVis, root_yaw: yv,
        angles: new Float32Array(this.angles),
        joints: forwardKinematics(xv, zv, this.yVis, yv, this.angles),
      };
    }
  }

  // =========================================================================
  // Live Articulated 3D Agent Simulator (exact JS mirror of sim_world.py)
  // =========================================================================
  class LiveAgentSim {
    constructor(seed = 42, initPos = null, arenaRadius = 16.0) {
      this.rng = makeRng(seed);
      this.arenaRadius = arenaRadius;
      this.x = initPos ? initPos[0] : (this.rng() * 2 - 1) * arenaRadius * 0.5;
      this.z = initPos ? initPos[1] : (this.rng() * 2 - 1) * arenaRadius * 0.5;
      this.yaw = initPos ? initPos[2] : (this.rng() * 2 - 1) * Math.PI;
      this.tick = 0;
      this.gaitPhase = this.rng() * 2 * Math.PI;
      this.curVf = 0; this.curVl = 0; this.curVyaw = 0;
      this.curY = STAND_HEIGHT;
      this.curAngles = new Float32Array(NUM_ANGLES);
      this.curAngles[9] = 0.45; this.curAngles[12] = 0.45;
      this.curAngles[15] = 0.18; this.curAngles[18] = 0.18;
      this.seg = this._sampleSegment(-1, 1); // Start with dynamic curved sprint!
      this.segTick = 0;
      this.featRing = [];
      this.prevFrame = null;
      this.jukePending = false;
    }

    _uniform(a, b) { return a + this.rng() * (b - a); }
    _randint(a, b) { return a + Math.floor(this.rng() * (b - a)); }

    _sampleSegment(prevBeh, forceBeh) {
      // Rich showcase playlist cycling through dynamic behaviors
      let b;
      if (forceBeh !== undefined && forceBeh !== null) {
        b = forceBeh;
      } else {
        const order = [1, 3, 4, 2, 5, 1, 6, 3];
        b = order[Math.floor(this.rng() * order.length)];
        if (b === prevBeh) b = (b % 6) + 1;
      }
      const sign = this.rng() < 0.5 ? -1.0 : 1.0;
      if (b === 0) return { behavior: 0, dur: this._randint(35, 55), speed: 0, turnRate: this._uniform(-0.3, 0.3), turnAccel: 0, sign, jumpH: 0, freq: 1.0 };
      if (b === 1) return { behavior: 1, dur: this._randint(65, 95), speed: this._uniform(4.0, 5.8), turnRate: sign * this._uniform(0.65, 1.45), turnAccel: this._uniform(-0.25, 0.25), sign, jumpH: 0, freq: 1.05 };
      if (b === 2) {
        const spd = this._uniform(2.5, 3.6);
        const rad = this._uniform(2.4, 4.2);
        return { behavior: 2, dur: this._randint(55, 85), speed: spd, turnRate: sign * spd / rad, turnAccel: 0, sign, jumpH: 0, freq: 1.0 };
      }
      if (b === 3) return { behavior: 3, dur: this._randint(44, 54), speed: this._uniform(3.4, 5.0), turnRate: this._uniform(-0.45, 0.45), turnAccel: 0, sign, jumpH: this._uniform(1.0, 1.42), freq: 1.0 };
      if (b === 4) return { behavior: 4, dur: this._randint(42, 54), speed: this._uniform(2.0, 3.1), turnRate: sign * this._uniform(0.25, 0.8), turnAccel: 0, sign, jumpH: 0, freq: 1.0 };
      if (b === 5) return { behavior: 5, dur: this._randint(38, 46), speed: this._uniform(4.4, 5.8), turnRate: sign * this._uniform(0.15, 0.6), turnAccel: 0, sign, jumpH: 0, freq: 1.0 };
      return { behavior: 6, dur: this._randint(55, 80), speed: this._uniform(1.3, 2.1), turnRate: sign * this._uniform(0.3, 0.8), turnAccel: 0, sign, jumpH: 0, freq: 1.0 };
    }

    triggerJuke() {
      this.jukePending = true;
    }

    triggerBehavior(bId) {
      this.seg = this._sampleSegment(this.seg.behavior, bId);
      this.segTick = 0;
    }

    _poseForBehavior(seg, localT, segDurSec, gp, spd, turn) {
      const u = clamp(localT / Math.max(segDurSec, 1e-4), 0.0, 1.0);
      const a = new Float32Array(NUM_ANGLES);
      a[9] = 0.45; a[12] = 0.45; a[15] = 0.18; a[18] = 0.18; a[8] = 0.12; a[11] = -0.12;
      let y = STAND_HEIGHT;
      const b = seg.behavior, s = seg.sign;

      if (b === 0) {
        const br = Math.sin(2 * Math.PI * 0.45 * localT * seg.freq);
        const sw = Math.sin(2 * Math.PI * 0.25 * localT);
        y = STAND_HEIGHT - 0.05 + 0.015 * br;
        a[0] = 0.08 + 0.02 * br; a[1] = 0.04 * sw; a[2] = 0.06; a[3] = 0.15 * s;
        a[5] = 0.35 * Math.sin(2 * Math.PI * 0.3 * localT);
        a[7] = 0.55 + 0.05 * br; a[9] = 1.25; a[10] = 0.65 - 0.05 * br; a[12] = 1.35;
        a[8] = 0.22; a[11] = -0.22; a[13] = 0.22 + 0.04 * sw; a[15] = 0.35; a[16] = -0.08 - 0.04 * sw; a[18] = 0.30;
      } else if (b === 1) {
        const sp = Math.sin(gp), cp = Math.cos(gp);
        const sn = clamp(spd / 5.5, 0.3, 1.2);
        const bank = clamp(-turn * 0.26 * sn, -0.48, 0.48);
        y = STAND_HEIGHT - 0.06 * sn + 0.055 * Math.abs(sp) * sn;
        a[0] = 0.22 * sn + 0.04 * cp; a[1] = bank; a[2] = 0.16 * sn;
        a[3] = -0.26 * sp * sn; a[4] = 0.35 * bank; a[5] = clamp(turn * 0.42, -0.65, 0.65); a[6] = -0.10;
        a[7] = -0.95 * sp * sn + 0.15; a[8] = 0.18; a[9] = 1.35 + 0.28 * Math.max(0, -sp);
        a[10] = 0.95 * sp * sn + 0.15; a[11] = -0.18; a[12] = 1.35 + 0.28 * Math.max(0, sp);
        a[13] = 0.92 * sp * sn + 0.12; a[14] = 0.05 * bank; a[15] = 0.25 + 1.15 * Math.max(0, -cp) * sn + 0.25 * Math.max(0, sp);
        a[16] = -0.92 * sp * sn + 0.12; a[17] = 0.05 * bank; a[18] = 0.25 + 1.15 * Math.max(0, cp) * sn + 0.25 * Math.max(0, -sp);
        a[19] = 0.08 * sn;
      } else if (b === 2) {
        const sp = Math.sin(gp), cp = Math.cos(gp);
        y = STAND_HEIGHT - 0.12 + 0.03 * Math.abs(sp);
        a[0] = 0.18; a[1] = -0.14 * s; a[2] = 0.14; a[3] = 0.12 * s + 0.08 * sp; a[6] = -0.05;
        a[7] = 0.95 + 0.10 * sp; a[8] = 0.25; a[9] = 1.10; a[10] = 1.15 - 0.10 * sp; a[11] = -0.18; a[12] = 0.95;
        a[13] = 0.35 + 0.28 * sp; a[14] = 0.28 * s * cp + 0.12; a[15] = 0.65 + 0.35 * Math.max(0, -sp);
        a[16] = 0.35 - 0.28 * sp; a[17] = -0.28 * s * cp - 0.12; a[18] = 0.65 + 0.35 * Math.max(0, sp);
      } else if (b === 3) {
        if (u < 0.20) {
          const p = u / 0.20, cr = Math.sin(p * Math.PI * 0.5);
          y = STAND_HEIGHT - 0.28 * cr;
          a[0] = 0.38 * cr; a[2] = 0.25 * cr; a[7] = -0.65 * cr; a[10] = -0.65 * cr; a[9] = 0.95; a[12] = 0.95;
          a[13] = 0.95 * cr; a[16] = 0.85 * cr; a[15] = 1.45 * cr; a[18] = 1.40 * cr;
        } else if (u < 0.78) {
          const f = (u - 0.20) / 0.58, arc = 4.0 * f * (1.0 - f), tk = Math.sin(f * Math.PI);
          y = STAND_HEIGHT + seg.jumpH * arc;
          a[0] = 0.28 - 0.35 * (f - 0.5); a[2] = 0.20 * tk;
          a[7] = 1.95 * tk + 0.45 * (1 - f); a[8] = 0.35 * tk; a[9] = 0.85 + 0.5 * tk;
          a[10] = 1.75 * tk + 0.35 * (1 - f); a[11] = -0.35 * tk; a[12] = 0.85 + 0.5 * tk;
          a[13] = 1.25 * tk + 0.25 * (1 - f); a[15] = 1.65 * tk + 0.25;
          a[16] = 0.65 * tk - 0.35 * (1 - f); a[18] = 1.35 * tk + 0.30;
        } else {
          const r = (u - 0.78) / 0.22, ab = Math.sin(r * Math.PI);
          y = STAND_HEIGHT - 0.26 * ab;
          a[0] = 0.36 * ab; a[2] = 0.22 * ab; a[7] = 0.55 * ab; a[10] = 0.55 * ab; a[9] = 1.10; a[12] = 1.10;
          a[13] = 0.90 * ab + 0.15; a[16] = 0.78 * ab; a[15] = 1.35 * ab + 0.20; a[18] = 1.25 * ab + 0.20;
        }
      } else if (b === 4) {
        if (u < 0.35) {
          const p = Math.sin((u / 0.35) * Math.PI * 0.5);
          y = STAND_HEIGHT - 0.10 * p; a[0] = 0.10; a[3] = -0.85 * s * p; a[5] = 0.55 * s * p;
          if (s > 0) { a[10] = 2.05 * p; a[11] = -0.55 * p; a[12] = 1.25 * p + 0.35; a[7] = 0.55 * p; a[9] = 1.10; }
          else { a[7] = 2.05 * p; a[8] = 0.55 * p; a[9] = 1.25 * p + 0.35; a[10] = 0.55 * p; a[12] = 1.10; }
          a[13] = 0.45 * p; a[15] = 0.65 * p + 0.2; a[16] = -0.20 * p; a[18] = 0.45 * p + 0.2;
        } else if (u < 0.62) {
          const p = (u - 0.35) / 0.27, sw = 0.5 - 0.5 * Math.cos(p * Math.PI);
          y = STAND_HEIGHT - 0.14 - 0.04 * Math.sin(p * Math.PI);
          a[0] = 0.10 + 0.32 * sw; a[2] = 0.25 * sw; a[3] = (-0.85 + 1.80 * sw) * s; a[5] = (0.55 - 1.10 * sw) * s;
          if (s > 0) { a[10] = 2.05 - 1.95 * sw; a[11] = -0.55 + 0.95 * sw; a[12] = 1.60 - 1.35 * sw; a[7] = 0.55 - 0.90 * sw; a[9] = 1.15; }
          else { a[7] = 2.05 - 1.95 * sw; a[8] = 0.55 - 0.95 * sw; a[9] = 1.60 - 1.35 * sw; a[10] = 0.55 - 0.90 * sw; a[12] = 1.15; }
          a[13] = 0.45 + 0.45 * sw; a[15] = 0.85 + 0.25 * sw; a[16] = -0.20 - 0.35 * sw; a[18] = 0.55;
        } else {
          const r = (u - 0.62) / 0.38, rc = 0.5 + 0.5 * Math.cos(r * Math.PI);
          y = STAND_HEIGHT - 0.14 * rc; a[0] = 0.38 * rc + 0.06; a[2] = 0.22 * rc; a[3] = 0.95 * s * rc; a[5] = -0.55 * s * rc;
          if (s > 0) { a[10] = 0.10 * rc + 0.55 * (1 - rc); a[11] = 0.40 * rc - 0.18 * (1 - rc); a[12] = 0.25 * rc + 1.10 * (1 - rc); a[7] = -0.35 * rc + 0.50 * (1 - rc); a[9] = 1.15; }
          else { a[7] = 0.10 * rc + 0.55 * (1 - rc); a[8] = -0.40 * rc + 0.18 * (1 - rc); a[9] = 0.25 * rc + 1.10 * (1 - rc); a[10] = -0.35 * rc + 0.50 * (1 - rc); a[12] = 1.15; }
          a[13] = 0.85 * rc + 0.15; a[15] = 1.05 * rc + 0.25; a[16] = -0.50 * rc; a[18] = 0.55 * rc + 0.22;
        }
      } else if (b === 5) {
        const env = Math.sin(u * Math.PI), tk = Math.pow(Math.max(0, env), 0.7);
        y = STAND_HEIGHT - 0.46 * tk;
        a[0] = 1.38 * tk; a[1] = 0.42 * s * tk; a[2] = 0.75 * tk; a[3] = 0.55 * s * tk; a[6] = 0.45 * tk;
        a[7] = 1.45 * tk + 0.2; a[8] = -0.25 * tk + 0.15; a[9] = 1.85 * tk + 0.35;
        a[10] = 1.45 * tk + 0.2; a[11] = 0.25 * tk - 0.15; a[12] = 1.85 * tk + 0.35;
        a[13] = 1.35 * tk + 0.15; a[15] = 1.95 * tk + 0.25; a[16] = 1.15 * tk; a[18] = 1.85 * tk + 0.25; a[19] = 0.45 * tk;
      } else {
        const sp = Math.sin(gp), cp = Math.cos(gp);
        const rc = 0.5 - 0.5 * Math.cos(2 * Math.PI * u * 1.5);
        y = STAND_HEIGHT - 0.28 + 0.025 * Math.abs(sp);
        a[0] = 0.42; a[2] = 0.32; a[3] = 0.25 * s * rc; a[5] = -0.15 * s * rc; a[6] = -0.22;
        a[7] = 0.85 + 0.85 * rc; a[8] = 0.15 - 0.22 * rc; a[9] = 1.25 - 0.90 * rc;
        a[10] = 0.75 + 0.95 * (1 - rc * 0.4); a[11] = -0.15 + 0.22 * rc; a[12] = 1.25 - 0.80 * rc;
        a[13] = 0.85 + 0.38 * sp; a[15] = 1.35 + 0.42 * Math.max(0, -cp);
        a[16] = 0.85 - 0.38 * sp; a[18] = 1.35 + 0.42 * Math.max(0, cp);
      }
      return { y, a };
    }

    step(model) {
      if (this.segTick >= this.seg.dur) {
        this.seg = this._sampleSegment(this.seg.behavior);
        this.segTick = 0;
      }
      const dist = Math.hypot(this.x, this.z);
      let bTurn = 0.0;
      if (dist > this.arenaRadius * 0.72) {
        const angC = Math.atan2(-this.x, -this.z);
        bTurn = clamp(wrapAngle(angC - this.yaw) * 2.4, -2.2, 2.2);
      }

      let isJuke = false;
      if (this.jukePending) {
        isJuke = true;
        this.jukePending = false;
        this.yaw = wrapAngle(this.yaw + (this.rng() < 0.5 ? 1 : -1) * this._uniform(2.3, 3.0));
        this.seg = { behavior: 1, dur: 65, speed: 5.4, turnRate: (this.rng() < 0.5 ? 1 : -1) * 0.9, turnAccel: 0, sign: 1, jumpH: 0, freq: 1.05 };
        this.segTick = 0;
      }

      const localT = this.segTick * DT;
      const segDurSec = this.seg.dur * DT;
      const u = localT / Math.max(segDurSec, 1e-4);
      const tVyaw = this.seg.turnRate + this.seg.turnAccel * localT + bTurn;
      let tVf = this.seg.speed, tVl = 0.0;
      if (this.seg.behavior === 2) { tVf = 0.25 * this.seg.speed; tVl = this.seg.sign * this.seg.speed; }
      else if (this.seg.behavior === 3) { tVf = this.seg.speed * ((u < 0.20 || u > 0.78) ? 0.65 : 1.10); }
      else if (this.seg.behavior === 4) { tVf = this.seg.speed * (u < 0.35 ? 0.35 : u < 0.62 ? 1.45 : 0.25); }
      else if (this.seg.behavior === 5) {
        tVf = this.seg.speed * (1.25 * Math.sin(u * Math.PI) + 0.15);
        tVl = 0.35 * this.seg.sign * this.seg.speed * Math.sin(u * Math.PI);
      }

      const aa = this.tick === 0 ? 1.0 : (isJuke ? 0.85 : 0.22);
      this.curVf += aa * (tVf - this.curVf);
      this.curVl += aa * (tVl - this.curVl);
      this.curVyaw += aa * (tVyaw - this.curVyaw);

      if (this.tick > 0) {
        this.yaw = wrapAngle(this.yaw + this.curVyaw * DT);
        const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
        this.x += (this.curVf * sy + this.curVl * cy) * DT;
        this.z += (this.curVf * cy - this.curVl * sy) * DT;
      }

      const gSpd = Math.hypot(this.curVf, this.curVl);
      this.gaitPhase += (2 * Math.PI * (0.85 + 0.36 * gSpd) * this.seg.freq) * DT;
      const tgt = this._poseForBehavior(this.seg, localT, segDurSec, this.gaitPhase, gSpd, this.curVyaw);
      const pa = this.tick === 0 ? 1.0 : (this.seg.behavior === 3 || this.seg.behavior === 4 || this.seg.behavior === 5 ? 0.55 : 0.36);
      this.curY += pa * (tgt.y - this.curY);
      for (let k = 0; k < NUM_ANGLES; k++) this.curAngles[k] += pa * (tgt.a[k] - this.curAngles[k]);

      const frame = {
        tick: this.tick,
        root_x: this.x, root_z: this.z, root_y: this.curY, root_yaw: this.yaw,
        v_fwd: this.curVf, v_lat: this.curVl, v_yaw: this.curVyaw,
        angles: new Float32Array(this.curAngles),
        behavior: this.seg.behavior,
        behaviorName: BEHAVIOR_NAMES[this.seg.behavior],
        isJuke,
      };
      frame.joints = forwardKinematics(frame.root_x, frame.root_z, frame.root_y, frame.root_yaw, frame.angles);

      if (model) {
        const feat = model.buildFrameFeat(frame, this.prevFrame);
        if (this.featRing.length === 0) {
          for (let w = 0; w < 8; w++) this.featRing.push(feat);
        } else {
          this.featRing.shift();
          this.featRing.push(feat);
        }
      }
      this.prevFrame = frame;
      this.tick += 1;
      this.segTick += 1;
      return frame;
    }

    encodePacket(model, frame, lod) {
      const spec = LOD_SPECS[lod];
      const { zQ, zInts } = model.encodeWindow(this.featRing, lod);
      const anc = quantizeAnchor(frame.root_x, frame.root_z, frame.root_yaw, spec);
      const bytes = packPacketBytes(anc, zInts, lod);
      return { zQ, zInts, anc, bytes, lod, byteLen: spec.bytes };
    }
  }

  // Gilbert-Elliott Lossy Channel Simulator
  class LossyChannel {
    constructor(seed = 1337) {
      this.rng = makeRng(seed);
      this.inBad = false;
      this.blackoutLeft = 0;
    }
    injectBlackout(ticks) {
      this.blackoutLeft = Math.max(this.blackoutLeft, ticks);
    }
    sampleDelivery(lossRate, bursty = true, meanBurst = 5.0, sendStride = 1) {
      if (this.blackoutLeft > 0) {
        this.blackoutLeft -= 1;
        return false;
      }
      if (lossRate <= 0.001) return true;
      if (!bursty) return this.rng() >= lossRate;
      const effBurst = Math.max(1.2, meanBurst / sendStride);
      const pB2G = Math.min(1.0, 1.0 / effBurst);
      const pG2B = Math.min(0.95, pB2G * lossRate / Math.max(0.05, 1.0 - lossRate));
      if (this.inBad) {
        if (this.rng() < pB2G) this.inBad = false;
      } else {
        if (this.rng() < pG2B) this.inBad = true;
      }
      return !this.inBad;
    }
  }

  return {
    DT, NUM_JOINTS, NUM_ANGLES, STAND_HEIGHT,
    BEHAVIOR_NAMES, BONE_EDGES, LOD_SPECS,
    forwardKinematics, mpjpeCm, quantizeAnchor,
    SLDCModel, SLDCClientState, BaselineClientState,
    LiveAgentSim, LossyChannel, makeRng,
  };
});
