//! LatentSync Core (SLDC v2) — Production Native Rust / C-ABI / WebAssembly Library.

pub mod codec;
pub mod simd_gemm;
pub mod weights;
pub mod wire;

use codec::{SldcDecodeInput, SldcEngine, SldcFrameState, SldcPoseOutput, SldcRigParams, SldcStats};

/// Opaque C-ABI / WASM Context wrapper.
pub struct SldcContext {
    pub engine: SldcEngine,
}

#[no_mangle]
pub unsafe extern "C" fn sldc_context_create(
    weights_blob: *const u8,
    weights_len: usize,
    max_entities: u32,
) -> *mut SldcContext {
    if weights_blob.is_null() || weights_len == 0 {
        return core::ptr::null_mut();
    }
    let slice = core::slice::from_raw_parts(weights_blob, weights_len);
    match SldcEngine::from_weights_bytes(slice, max_entities as usize) {
        Some(engine) => Box::into_raw(Box::new(SldcContext { engine })),
        None => core::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sldc_context_destroy(ctx: *mut SldcContext) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn sldc_set_rig(
    ctx: *mut SldcContext,
    entity_id: u32,
    rig: *const SldcRigParams,
) -> i32 {
    if ctx.is_null() || rig.is_null() {
        return -1;
    }
    let ctx_ref = &mut *ctx;
    if ctx_ref.engine.set_rig(entity_id as usize, *rig) { 0 } else { -2 }
}

#[no_mangle]
pub unsafe extern "C" fn sldc_reset_entity(ctx: *mut SldcContext, entity_id: u32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let ctx_ref = &mut *ctx;
    if ctx_ref.engine.reset_entity(entity_id as usize) { 0 } else { -2 }
}

/// Enable (1) or disable (0) closed-form Contact-Locked 2-Bone Leg IK (enabled by default).
#[no_mangle]
pub unsafe extern "C" fn sldc_set_contact_ik(ctx: *mut SldcContext, enabled: u8) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    (*ctx).engine.enable_contact_ik = enabled != 0;
    0
}

#[no_mangle]
pub unsafe extern "C" fn sldc_encode(
    ctx: *mut SldcContext,
    entity_id: u32,
    state: *const SldcFrameState,
    lod: u8,
    fallback_thresh_m: f32,
    tick_seq: u16,
    out_pkt: *mut u8,
    out_len: *mut usize,
) -> i32 {
    if ctx.is_null() || state.is_null() || out_pkt.is_null() || out_len.is_null() {
        return -1;
    }
    let ctx_ref = &mut *ctx;
    let cap = (*out_len).max(64);
    let out_slice = core::slice::from_raw_parts_mut(out_pkt, cap);
    match ctx_ref.engine.encode(entity_id as usize, &*state, lod, fallback_thresh_m, tick_seq, out_slice) {
        Some(n) => {
            *out_len = n;
            0
        }
        None => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sldc_decode_batch(
    ctx: *mut SldcContext,
    inputs: *const SldcDecodeInput,
    count: usize,
    outputs: *mut SldcPoseOutput,
) -> i32 {
    if ctx.is_null() || (count > 0 && (inputs.is_null() || outputs.is_null())) {
        return -1;
    }
    let ctx_ref = &mut *ctx;
    let in_slice = if count == 0 { &[] } else { core::slice::from_raw_parts(inputs, count) };
    let out_slice = if count == 0 { &mut [] } else { core::slice::from_raw_parts_mut(outputs, count) };
    if ctx_ref.engine.decode_batch(in_slice, out_slice) { 0 } else { -2 }
}

#[no_mangle]
pub unsafe extern "C" fn sldc_get_stats(ctx: *const SldcContext, out_stats: *mut SldcStats) -> i32 {
    if ctx.is_null() || out_stats.is_null() {
        return -1;
    }
    *out_stats = (*ctx).engine.stats;
    0
}

// =============================================================================
// Minimal Linear-Memory Allocator Helpers for Standalone WASM Host Consumption
// =============================================================================
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn wasm_alloc(bytes: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(bytes);
    let ptr = v.as_mut_ptr();
    core::mem::forget(v);
    ptr
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, bytes: usize) {
    if !ptr.is_null() && bytes > 0 {
        drop(Vec::from_raw_parts(ptr, 0, bytes));
    }
}
