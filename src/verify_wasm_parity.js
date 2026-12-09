/**
 * Phase 5 WebAssembly Cross-Language Parity Test:
 * Loads standalone latentsync_core.wasm directly in Node.js (zero dependencies!)
 * and verifies < 0.001 cm mean 3D joint parity against PyTorch reference across
 * 180 ticks of 30% bursty loss + injected OOD fallback keyframe + custom cross-rig!
 */
const fs = require("fs");
const path = require("path");

async function main() {
  const root = path.join(__dirname, "..");
  const wasmPath = path.join(root, "native", "latentsync-core", "target", "wasm32-unknown-unknown", "release", "latentsync_core.wasm");
  const weightsPath = path.join(root, "artifacts", "sldc_v2_prod.sldcw");
  const fixPath = path.join(root, "artifacts", "v2_parity_fixture.bin");

  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const mem = () => ex.memory.buffer;

  // Load weights into WASM linear memory
  const wBytes = fs.readFileSync(weightsPath);
  const wPtr = ex.wasm_alloc(wBytes.length);
  new Uint8Array(mem(), wPtr, wBytes.length).set(wBytes);

  const ctx = ex.sldc_context_create(wPtr, wBytes.length, 4);
  if (!ctx) throw new Error("WASM sldc_context_create failed");
  ex.wasm_free(wPtr, wBytes.length);

  // Parse flat binary parity fixture
  const fb = fs.readFileSync(fixPath);
  const dv = new DataView(fb.buffer, fb.byteOffset, fb.byteLength);
  let pos = 0;
  const u32 = () => { const v = dv.getUint32(pos, true); pos += 4; return v; };
  const f32 = () => { const v = dv.getFloat32(pos, true); pos += 4; return v; };
  const f32Arr = (n) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = f32(); return a; };
  const u8Arr = (n) => { const a = new Uint8Array(n); for (let i = 0; i < n; i++) a[i] = fb[pos++]; return a; };

  const T = u32();
  const lod = u32();
  const rigLengths = f32Arr(16);
  const legLen = f32();
  const rx = f32Arr(T), rz = f32Arr(T), ry = f32Arr(T), ryaw = f32Arr(T);
  const vf = f32Arr(T), vl = f32Arr(T), vyaw = f32Arr(T);
  const bdirs = f32Arr(T * 48);
  const pktMask = u8Arr(T);
  const fbMask = u8Arr(T);
  const expJoints = f32Arr(T * 51);

  // Set custom rig (17 floats = 68 bytes)
  const rigPtr = ex.wasm_alloc(68);
  const rigView = new Float32Array(mem(), rigPtr, 17);
  rigView.set(rigLengths, 0);
  rigView[16] = legLen;
  if (ex.sldc_set_rig(ctx, 0, rigPtr) !== 0) throw new Error("WASM sldc_set_rig failed");

  // Allocate reusable struct buffers in WASM linear memory (32-bit pointers on wasm32!)
  // SldcFrameState: 7 floats + 48 floats = 55 * 4 = 220 bytes
  const statePtr = ex.wasm_alloc(220);
  const pktPtr = ex.wasm_alloc(64);
  const lenPtr = ex.wasm_alloc(4);
  // SldcDecodeInput on wasm32: u32 entity_id (4) + *const u8 (4) + usize (4) = 12 bytes
  const inpPtr = ex.wasm_alloc(12);
  // SldcPoseOutput: 4 floats + 48 floats + 51 floats + 2 u8 (+2 pad) = 416 bytes
  const outPtr = ex.wasm_alloc(420);

  let sumErrCm = 0;
  let maxErrCm = 0;
  const t0 = performance.now();

  for (let t = 0; t < T; t++) {
    const sf = new Float32Array(mem(), statePtr, 55);
    sf[0] = rx[t]; sf[1] = rz[t]; sf[2] = ry[t]; sf[3] = ryaw[t];
    sf[4] = vf[t]; sf[5] = vl[t]; sf[6] = vyaw[t];
    sf.set(bdirs.subarray(t * 48, (t + 1) * 48), 7);

    new Uint32Array(mem(), lenPtr, 1)[0] = 64;
    const thresh = fbMask[t] ? 1e-6 : 0.0;
    const rc = ex.sldc_encode(ctx, 0, statePtr, lod, thresh, t, pktPtr, lenPtr);
    if (rc !== 0) throw new Error("WASM sldc_encode failed: " + rc);
    const pktLen = new Uint32Array(mem(), lenPtr, 1)[0];

    const iv = new Uint32Array(mem(), inpPtr, 3);
    iv[0] = 0;
    iv[1] = pktMask[t] ? pktPtr : 0;
    iv[2] = pktMask[t] ? pktLen : 0;

    if (ex.sldc_decode_batch(ctx, inpPtr, 1, outPtr) !== 0) throw new Error("WASM sldc_decode_batch failed");

    // joints starts at float offset 4 + 48 = 52 (byte offset 208)
    const outFloats = new Float32Array(mem(), outPtr, 103);
    let fErr = 0;
    for (let j = 0; j < 17; j++) {
      const o = 52 + j * 3;
      const e = (t * 17 + j) * 3;
      const d0 = outFloats[o] - expJoints[e];
      const d1 = outFloats[o + 1] - expJoints[e + 1];
      const d2 = outFloats[o + 2] - expJoints[e + 2];
      fErr += Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2) * 100.0;
    }
    fErr /= 17.0;
    sumErrCm += fErr;
    if (fErr > maxErrCm) maxErrCm = fErr;
  }

  const ms = (performance.now() - t0) / T;
  const meanCm = sumErrCm / T;
  console.log(`WASM vs PyTorch Parity (${T} ticks, 30% bursty loss + OOD fallback + custom rig):`);
  console.log(`  WASM binary size:    ${(wasmBytes.length / 1024).toFixed(1)} KB`);
  console.log(`  Mean 3D joint diff:  ${meanCm.toFixed(6)} cm (Exit criterion: < 0.001 cm)`);
  console.log(`  Max  3D joint diff:  ${maxErrCm.toFixed(6)} cm`);
  console.log(`  WASM runtime:        ${ms.toFixed(3)} ms/tick (encode + decode + 17-joint FK)`);

  ex.sldc_context_destroy(ctx);
  if (meanCm >= 0.001) {
    console.error("WASM PARITY FAILED!");
    process.exit(1);
  }
  console.log("WASM PARITY CHECK PASSED!");
}

main().catch((e) => { console.error(e); process.exit(1); });
