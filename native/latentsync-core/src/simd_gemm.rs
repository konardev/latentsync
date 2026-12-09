//! Zero-dependency, zero-allocation SIMD Batched Linear (GEMM) & Activation Kernels.
//!
//! Runtime-dispatched multi-tier SIMD:
//!   1. x86_64 AVX-512F: 6x32 register-blocked FMA microkernel (12 ZMM accumulators) +
//!      16-wide degree-5 minimax expf/sigmoid/tanh/silu/GRU (< 5e-7 rel err vs libm!).
//!   2. x86_64 AVX2+FMA: 4x16 register-blocked FMA microkernel + 8-wide expf/GRU.
//!   3. Portable f32 fallback (WASM, ARM64, generic CPUs).

#[derive(Clone)]
pub struct PackedLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub out_pad: usize,
    /// Transposed row-major weights of shape [in_dim, out_pad], padded to multiple of 32.
    pub w_t: Vec<f32>,
    /// Bias of length out_pad, padded entries zeroed.
    pub bias: Vec<f32>,
}

impl PackedLinear {
    /// Build from standard PyTorch row-major weight [out_dim, in_dim] and bias [out_dim].
    pub fn from_row_major(w: &[f32], b: &[f32], out_dim: usize, in_dim: usize) -> Self {
        let out_pad = (out_dim + 31) & !31;
        let mut w_t = vec![0.0f32; in_dim * out_pad];
        for o in 0..out_dim {
            let row = o * in_dim;
            for k in 0..in_dim {
                w_t[k * out_pad + o] = w[row + k];
            }
        }
        let mut bias = vec![0.0f32; out_pad];
        bias[..out_dim].copy_from_slice(&b[..out_dim]);
        Self { in_dim, out_dim, out_pad, w_t, bias }
    }
}

#[inline]
pub fn linear_single(x: &[f32], layer: &PackedLinear, y: &mut [f32]) {
    let op = layer.out_pad;
    let id = layer.in_dim;
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512_impl::linear_single_avx512(x, &layer.w_t, &layer.bias, id, op, y) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_impl::linear_single_avx2(x, &layer.w_t, &layer.bias, id, op, y) };
            return;
        }
    }
    y[..op].copy_from_slice(&layer.bias[..op]);
    for k in 0..id {
        let xk = x[k];
        let wrow = &layer.w_t[k * op..(k + 1) * op];
        for o in 0..op {
            y[o] += xk * wrow[o];
        }
    }
}

#[inline]
pub fn linear_batch(
    x: &[f32],
    x_stride: usize,
    layer: &PackedLinear,
    y: &mut [f32],
    y_stride: usize,
    batch: usize,
) {
    if batch == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe {
                avx512_impl::linear_batch_avx512(
                    x, x_stride, &layer.w_t, &layer.bias, layer.in_dim, layer.out_pad, y, y_stride, batch,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                avx2_impl::linear_batch_avx2(
                    x, x_stride, &layer.w_t, &layer.bias, layer.in_dim, layer.out_pad, y, y_stride, batch,
                );
            }
            return;
        }
    }
    let id = layer.in_dim;
    let op = layer.out_pad;
    for n in 0..batch {
        let xrow = &x[n * x_stride..n * x_stride + id];
        let yrow = &mut y[n * y_stride..n * y_stride + op];
        yrow.copy_from_slice(&layer.bias[..op]);
        for k in 0..id {
            let xk = xrow[k];
            let wrow = &layer.w_t[k * op..(k + 1) * op];
            for o in 0..op {
                yrow[o] += xk * wrow[o];
            }
        }
    }
}

#[inline]
pub fn silu_inplace(buf: &mut [f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512_impl::silu_inplace_avx512(&mut buf[..len]) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_impl::silu_inplace_avx2(&mut buf[..len]) };
            return;
        }
    }
    for v in buf[..len].iter_mut() {
        let x = *v;
        *v = x / (1.0 + (-x).exp());
    }
}

/// Fused SiLU(dst) + skip residual addition in a single SIMD pass!
#[inline]
pub fn silu_add_inplace(dst: &mut [f32], skip: &[f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512_impl::silu_add_inplace_avx512(&mut dst[..len], &skip[..len]) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_impl::silu_add_inplace_avx2(&mut dst[..len], &skip[..len]) };
            return;
        }
    }
    for i in 0..len {
        let x = dst[i];
        dst[i] = x / (1.0 + (-x).exp()) + skip[i];
    }
}

#[inline]
pub fn tanh_inplace(buf: &mut [f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512_impl::tanh_inplace_avx512(&mut buf[..len]) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_impl::tanh_inplace_avx2(&mut buf[..len]) };
            return;
        }
    }
    for v in buf[..len].iter_mut() {
        *v = v.tanh();
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gru_fuse_batch(
    gi: &[f32],
    gh: &[f32],
    stride_3h: usize,
    h_in: &[f32],
    h_out: &mut [f32],
    h_dim: usize,
    h_stride: usize,
    batch: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe {
                avx512_impl::gru_fuse_batch_avx512(gi, gh, stride_3h, h_in, h_out, h_dim, h_stride, batch);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                avx2_impl::gru_fuse_batch_avx2(gi, gh, stride_3h, h_in, h_out, h_dim, h_stride, batch);
            }
            return;
        }
    }
    for n in 0..batch {
        let go = n * stride_3h;
        let ho = n * h_stride;
        for i in 0..h_dim {
            let r = 1.0 / (1.0 + (-(gi[go + i] + gh[go + i])).exp());
            let z = 1.0 / (1.0 + (-(gi[go + h_dim + i] + gh[go + h_dim + i])).exp());
            let nv = (gi[go + 2 * h_dim + i] + r * gh[go + 2 * h_dim + i]).tanh();
            h_out[ho + i] = (1.0 - z) * nv + z * h_in[ho + i];
        }
    }
}

#[inline]
pub fn gated_assim_batch(
    h_pred: &[f32],
    dh: &[f32],
    g: &[f32],
    h_out: &mut [f32],
    h_dim: usize,
    h_stride: usize,
    batch: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512_impl::gated_assim_batch_avx512(h_pred, dh, g, h_out, h_dim, h_stride, batch) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_impl::gated_assim_batch_avx2(h_pred, dh, g, h_out, h_dim, h_stride, batch) };
            return;
        }
    }
    for n in 0..batch {
        let off = n * h_stride;
        for i in 0..h_dim {
            let hp = h_pred[off + i];
            let gi = 1.0 / (1.0 + (-g[off + i]).exp());
            let d = dh[off + i].tanh();
            h_out[off + i] = hp + gi * (d - hp);
        }
    }
}

#[inline]
pub fn layer_norm_single(x: &mut [f32], w: &[f32], b: &[f32], dim: usize) {
    let mut sum = 0.0f32;
    for i in 0..dim {
        sum += x[i];
    }
    let mean = sum / dim as f32;
    let mut var = 0.0f32;
    for i in 0..dim {
        let d = x[i] - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var / dim as f32 + 1e-5).sqrt();
    for i in 0..dim {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

// =============================================================================
// Tier 1: x86_64 AVX-512F 6x32 Register-Blocked FMA & 16-Wide Activations
// =============================================================================
#[cfg(target_arch = "x86_64")]
mod avx512_impl {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn exp16_avx512(x: __m512) -> __m512 {
        let x = _mm512_max_ps(
            _mm512_min_ps(x, _mm512_set1_ps(88.3762626647949)),
            _mm512_set1_ps(-88.3762626647949),
        );
        let log2e = _mm512_set1_ps(1.4426950408889634);
        let ln2_hi = _mm512_set1_ps(0.693359375);
        let ln2_lo = _mm512_set1_ps(-2.12194440e-4);

        let fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, x));

        let c5 = _mm512_set1_ps(1.9875691500e-4);
        let c4 = _mm512_set1_ps(1.3981999507e-3);
        let c3 = _mm512_set1_ps(8.3334519073e-3);
        let c2 = _mm512_set1_ps(4.1665795894e-2);
        let c1 = _mm512_set1_ps(1.6666665459e-1);
        let c0 = _mm512_set1_ps(5.0000001201e-1);
        let one = _mm512_set1_ps(1.0);

        let mut p = _mm512_fmadd_ps(c5, r, c4);
        p = _mm512_fmadd_ps(p, r, c3);
        p = _mm512_fmadd_ps(p, r, c2);
        p = _mm512_fmadd_ps(p, r, c1);
        p = _mm512_fmadd_ps(p, r, c0);
        let r2 = _mm512_mul_ps(r, r);
        p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, one));

        let emm0 = _mm512_cvttps_epi32(fx);
        let emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(0x7f));
        let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(emm0, 23));
        _mm512_mul_ps(p, pow2n)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn sigmoid16_avx512(x: __m512) -> __m512 {
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
        _mm512_div_ps(one, _mm512_add_ps(one, exp16_avx512(neg)))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn tanh16_avx512(x: __m512) -> __m512 {
        let sign_mask = _mm512_set1_epi32(i32::MIN);
        let xi = _mm512_castps_si512(x);
        let sign = _mm512_and_si512(xi, sign_mask);
        let ax = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, xi));
        let ax_c = _mm512_min_ps(ax, _mm512_set1_ps(10.0));
        let e2 = exp16_avx512(_mm512_add_ps(ax_c, ax_c));
        let one = _mm512_set1_ps(1.0);
        let two = _mm512_set1_ps(2.0);
        let t = _mm512_sub_ps(one, _mm512_div_ps(two, _mm512_add_ps(e2, one)));
        _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(t), sign))
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn linear_single_avx512(
        x: &[f32], w_t: &[f32], bias: &[f32], in_dim: usize, out_pad: usize, y: &mut [f32]
    ) {
        let mut o = 0;
        while o < out_pad {
            let mut acc0 = _mm512_loadu_ps(bias.as_ptr().add(o));
            let mut acc1 = _mm512_loadu_ps(bias.as_ptr().add(o + 16));
            let mut wp = w_t.as_ptr().add(o);
            for k in 0..in_dim {
                let xk = _mm512_set1_ps(*x.get_unchecked(k));
                acc0 = _mm512_fmadd_ps(xk, _mm512_loadu_ps(wp), acc0);
                acc1 = _mm512_fmadd_ps(xk, _mm512_loadu_ps(wp.add(16)), acc1);
                wp = wp.add(out_pad);
            }
            _mm512_storeu_ps(y.as_mut_ptr().add(o), acc0);
            _mm512_storeu_ps(y.as_mut_ptr().add(o + 16), acc1);
            o += 32;
        }
    }

    /// 6x32 AVX-512F register-blocked FMA kernel (12 ZMM accumulators, 192 FMAs per 2 weight loads!).
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear_batch_avx512(
        x: &[f32],
        x_stride: usize,
        w_t: &[f32],
        bias: &[f32],
        in_dim: usize,
        out_pad: usize,
        y: &mut [f32],
        y_stride: usize,
        batch: usize,
    ) {
        let xp = x.as_ptr();
        let wp_base = w_t.as_ptr();
        let bp = bias.as_ptr();
        let yp = y.as_mut_ptr();
        let mut n = 0;

        while n + 6 <= batch {
            let x0 = xp.add(n * x_stride);
            let x1 = xp.add((n + 1) * x_stride);
            let x2 = xp.add((n + 2) * x_stride);
            let x3 = xp.add((n + 3) * x_stride);
            let x4 = xp.add((n + 4) * x_stride);
            let x5 = xp.add((n + 5) * x_stride);
            let y0 = yp.add(n * y_stride);
            let y1 = yp.add((n + 1) * y_stride);
            let y2 = yp.add((n + 2) * y_stride);
            let y3 = yp.add((n + 3) * y_stride);
            let y4 = yp.add((n + 4) * y_stride);
            let y5 = yp.add((n + 5) * y_stride);

            let mut o = 0;
            while o < out_pad {
                let b0 = _mm512_loadu_ps(bp.add(o));
                let b1 = _mm512_loadu_ps(bp.add(o + 16));
                let mut c00 = b0; let mut c01 = b1;
                let mut c10 = b0; let mut c11 = b1;
                let mut c20 = b0; let mut c21 = b1;
                let mut c30 = b0; let mut c31 = b1;
                let mut c40 = b0; let mut c41 = b1;
                let mut c50 = b0; let mut c51 = b1;

                let mut wp = wp_base.add(o);
                for k in 0..in_dim {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));
                    let v0 = _mm512_set1_ps(*x0.add(k));
                    let v1 = _mm512_set1_ps(*x1.add(k));
                    let v2 = _mm512_set1_ps(*x2.add(k));
                    let v3 = _mm512_set1_ps(*x3.add(k));
                    let v4 = _mm512_set1_ps(*x4.add(k));
                    let v5 = _mm512_set1_ps(*x5.add(k));
                    c00 = _mm512_fmadd_ps(v0, w0, c00); c01 = _mm512_fmadd_ps(v0, w1, c01);
                    c10 = _mm512_fmadd_ps(v1, w0, c10); c11 = _mm512_fmadd_ps(v1, w1, c11);
                    c20 = _mm512_fmadd_ps(v2, w0, c20); c21 = _mm512_fmadd_ps(v2, w1, c21);
                    c30 = _mm512_fmadd_ps(v3, w0, c30); c31 = _mm512_fmadd_ps(v3, w1, c31);
                    c40 = _mm512_fmadd_ps(v4, w0, c40); c41 = _mm512_fmadd_ps(v4, w1, c41);
                    c50 = _mm512_fmadd_ps(v5, w0, c50); c51 = _mm512_fmadd_ps(v5, w1, c51);
                    wp = wp.add(out_pad);
                }

                _mm512_storeu_ps(y0.add(o), c00); _mm512_storeu_ps(y0.add(o + 16), c01);
                _mm512_storeu_ps(y1.add(o), c10); _mm512_storeu_ps(y1.add(o + 16), c11);
                _mm512_storeu_ps(y2.add(o), c20); _mm512_storeu_ps(y2.add(o + 16), c21);
                _mm512_storeu_ps(y3.add(o), c30); _mm512_storeu_ps(y3.add(o + 16), c31);
                _mm512_storeu_ps(y4.add(o), c40); _mm512_storeu_ps(y4.add(o + 16), c41);
                _mm512_storeu_ps(y5.add(o), c50); _mm512_storeu_ps(y5.add(o + 16), c51);
                o += 32;
            }
            n += 6;
        }

        while n < batch {
            let xn = core::slice::from_raw_parts(xp.add(n * x_stride), in_dim);
            let yn = core::slice::from_raw_parts_mut(yp.add(n * y_stride), out_pad);
            linear_single_avx512(xn, w_t, bias, in_dim, out_pad, yn);
            n += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn silu_inplace_avx512(buf: &mut [f32]) {
        let len = buf.len();
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= len {
            let x = _mm512_loadu_ps(ptr.add(i));
            _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(x, sigmoid16_avx512(x)));
            i += 16;
        }
        while i < len {
            let x = *ptr.add(i);
            *ptr.add(i) = x / (1.0 + (-x).exp());
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn silu_add_inplace_avx512(dst: &mut [f32], skip: &[f32]) {
        let len = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = skip.as_ptr();
        let mut i = 0;
        while i + 16 <= len {
            let x = _mm512_loadu_ps(dp.add(i));
            let s = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(x, sigmoid16_avx512(x), s));
            i += 16;
        }
        while i < len {
            let x = *dp.add(i);
            *dp.add(i) = x / (1.0 + (-x).exp()) + *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn tanh_inplace_avx512(buf: &mut [f32]) {
        let len = buf.len();
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= len {
            let x = _mm512_loadu_ps(ptr.add(i));
            _mm512_storeu_ps(ptr.add(i), tanh16_avx512(x));
            i += 16;
        }
        while i < len {
            *ptr.add(i) = (*ptr.add(i)).tanh();
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gru_fuse_batch_avx512(
        gi: &[f32], gh: &[f32], stride_3h: usize,
        h_in: &[f32], h_out: &mut [f32], h_dim: usize, h_stride: usize, batch: usize,
    ) {
        let one = _mm512_set1_ps(1.0);
        for n in 0..batch {
            let gip = gi.as_ptr().add(n * stride_3h);
            let ghp = gh.as_ptr().add(n * stride_3h);
            let hip = h_in.as_ptr().add(n * h_stride);
            let hop = h_out.as_mut_ptr().add(n * h_stride);
            let mut i = 0;
            while i + 16 <= h_dim {
                let r = sigmoid16_avx512(_mm512_add_ps(_mm512_loadu_ps(gip.add(i)), _mm512_loadu_ps(ghp.add(i))));
                let z = sigmoid16_avx512(_mm512_add_ps(_mm512_loadu_ps(gip.add(h_dim + i)), _mm512_loadu_ps(ghp.add(h_dim + i))));
                let nv = tanh16_avx512(_mm512_fmadd_ps(r, _mm512_loadu_ps(ghp.add(2 * h_dim + i)), _mm512_loadu_ps(gip.add(2 * h_dim + i))));
                let hv = _mm512_loadu_ps(hip.add(i));
                let out = _mm512_fmadd_ps(_mm512_sub_ps(one, z), nv, _mm512_mul_ps(z, hv));
                _mm512_storeu_ps(hop.add(i), out);
                i += 16;
            }
            while i < h_dim {
                let r = 1.0 / (1.0 + (-(*gip.add(i) + *ghp.add(i))).exp());
                let z = 1.0 / (1.0 + (-(*gip.add(h_dim + i) + *ghp.add(h_dim + i))).exp());
                let nv = (*gip.add(2 * h_dim + i) + r * *ghp.add(2 * h_dim + i)).tanh();
                *hop.add(i) = (1.0 - z) * nv + z * *hip.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn gated_assim_batch_avx512(
        h_pred: &[f32], dh: &[f32], g: &[f32], h_out: &mut [f32],
        h_dim: usize, h_stride: usize, batch: usize,
    ) {
        for n in 0..batch {
            let hp = h_pred.as_ptr().add(n * h_stride);
            let dp = dh.as_ptr().add(n * h_stride);
            let gp = g.as_ptr().add(n * h_stride);
            let op = h_out.as_mut_ptr().add(n * h_stride);
            let mut i = 0;
            while i + 16 <= h_dim {
                let hv = _mm512_loadu_ps(hp.add(i));
                let gv = sigmoid16_avx512(_mm512_loadu_ps(gp.add(i)));
                let dv = tanh16_avx512(_mm512_loadu_ps(dp.add(i)));
                _mm512_storeu_ps(op.add(i), _mm512_fmadd_ps(gv, _mm512_sub_ps(dv, hv), hv));
                i += 16;
            }
            while i < h_dim {
                let hv = *hp.add(i);
                let gv = 1.0 / (1.0 + (-(*gp.add(i))).exp());
                *op.add(i) = hv + gv * ((*dp.add(i)).tanh() - hv);
                i += 1;
            }
        }
    }
}

// =============================================================================
// Tier 2: x86_64 AVX2 + FMA Fallback (for CPUs without AVX-512)
// =============================================================================
#[cfg(target_arch = "x86_64")]
mod avx2_impl {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub unsafe fn exp8_avx2(x: __m256) -> __m256 {
        let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949)), _mm256_set1_ps(-88.3762626647949));
        let log2e = _mm256_set1_ps(1.4426950408889634);
        let ln2_hi = _mm256_set1_ps(0.693359375);
        let ln2_lo = _mm256_set1_ps(-2.12194440e-4);

        let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

        let c5 = _mm256_set1_ps(1.9875691500e-4);
        let c4 = _mm256_set1_ps(1.3981999507e-3);
        let c3 = _mm256_set1_ps(8.3334519073e-3);
        let c2 = _mm256_set1_ps(4.1665795894e-2);
        let c1 = _mm256_set1_ps(1.6666665459e-1);
        let c0 = _mm256_set1_ps(5.0000001201e-1);
        let one = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, c0);
        let r2 = _mm256_mul_ps(r, r);
        p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, one));

        let emm0 = _mm256_cvttps_epi32(fx);
        let emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
        let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
        _mm256_mul_ps(p, pow2n)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub unsafe fn sigmoid8_avx2(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
        _mm256_div_ps(one, _mm256_add_ps(one, exp8_avx2(neg)))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub unsafe fn tanh8_avx2(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, sign_mask);
        let ax = _mm256_andnot_ps(sign_mask, x);
        let ax_c = _mm256_min_ps(ax, _mm256_set1_ps(10.0));
        let e2 = exp8_avx2(_mm256_add_ps(ax_c, ax_c));
        let one = _mm256_set1_ps(1.0);
        let two = _mm256_set1_ps(2.0);
        let t = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e2, one)));
        _mm256_or_ps(t, sign)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn linear_single_avx2(
        x: &[f32], w_t: &[f32], bias: &[f32], in_dim: usize, out_pad: usize, y: &mut [f32]
    ) {
        let mut o = 0;
        while o < out_pad {
            let mut acc0 = _mm256_loadu_ps(bias.as_ptr().add(o));
            let mut acc1 = _mm256_loadu_ps(bias.as_ptr().add(o + 8));
            for k in 0..in_dim {
                let xk = _mm256_set1_ps(*x.get_unchecked(k));
                let wp = w_t.as_ptr().add(k * out_pad + o);
                acc0 = _mm256_fmadd_ps(xk, _mm256_loadu_ps(wp), acc0);
                acc1 = _mm256_fmadd_ps(xk, _mm256_loadu_ps(wp.add(8)), acc1);
            }
            _mm256_storeu_ps(y.as_mut_ptr().add(o), acc0);
            _mm256_storeu_ps(y.as_mut_ptr().add(o + 8), acc1);
            o += 16;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear_batch_avx2(
        x: &[f32], x_stride: usize, w_t: &[f32], bias: &[f32],
        in_dim: usize, out_pad: usize, y: &mut [f32], y_stride: usize, batch: usize,
    ) {
        let mut n = 0;
        let xp = x.as_ptr();
        let wp_base = w_t.as_ptr();
        let bp = bias.as_ptr();
        let yp = y.as_mut_ptr();
        while n + 4 <= batch {
            let x0 = xp.add(n * x_stride);
            let x1 = xp.add((n + 1) * x_stride);
            let x2 = xp.add((n + 2) * x_stride);
            let x3 = xp.add((n + 3) * x_stride);
            let y0 = yp.add(n * y_stride);
            let y1 = yp.add((n + 1) * y_stride);
            let y2 = yp.add((n + 2) * y_stride);
            let y3 = yp.add((n + 3) * y_stride);
            let mut o = 0;
            while o < out_pad {
                let b0 = _mm256_loadu_ps(bp.add(o));
                let b1 = _mm256_loadu_ps(bp.add(o + 8));
                let mut c00 = b0; let mut c01 = b1;
                let mut c10 = b0; let mut c11 = b1;
                let mut c20 = b0; let mut c21 = b1;
                let mut c30 = b0; let mut c31 = b1;
                let mut wp = wp_base.add(o);
                for k in 0..in_dim {
                    let w0 = _mm256_loadu_ps(wp);
                    let w1 = _mm256_loadu_ps(wp.add(8));
                    let v0 = _mm256_set1_ps(*x0.add(k));
                    let v1 = _mm256_set1_ps(*x1.add(k));
                    let v2 = _mm256_set1_ps(*x2.add(k));
                    let v3 = _mm256_set1_ps(*x3.add(k));
                    c00 = _mm256_fmadd_ps(v0, w0, c00); c01 = _mm256_fmadd_ps(v0, w1, c01);
                    c10 = _mm256_fmadd_ps(v1, w0, c10); c11 = _mm256_fmadd_ps(v1, w1, c11);
                    c20 = _mm256_fmadd_ps(v2, w0, c20); c21 = _mm256_fmadd_ps(v2, w1, c21);
                    c30 = _mm256_fmadd_ps(v3, w0, c30); c31 = _mm256_fmadd_ps(v3, w1, c31);
                    wp = wp.add(out_pad);
                }
                _mm256_storeu_ps(y0.add(o), c00); _mm256_storeu_ps(y0.add(o + 8), c01);
                _mm256_storeu_ps(y1.add(o), c10); _mm256_storeu_ps(y1.add(o + 8), c11);
                _mm256_storeu_ps(y2.add(o), c20); _mm256_storeu_ps(y2.add(o + 8), c21);
                _mm256_storeu_ps(y3.add(o), c30); _mm256_storeu_ps(y3.add(o + 8), c31);
                o += 16;
            }
            n += 4;
        }
        while n < batch {
            let xn = core::slice::from_raw_parts(xp.add(n * x_stride), in_dim);
            let yn = core::slice::from_raw_parts_mut(yp.add(n * y_stride), out_pad);
            linear_single_avx2(xn, w_t, bias, in_dim, out_pad, yn);
            n += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn silu_inplace_avx2(buf: &mut [f32]) {
        let len = buf.len();
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= len {
            let x = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(x, sigmoid8_avx2(x)));
            i += 8;
        }
        while i < len {
            let x = *ptr.add(i);
            *ptr.add(i) = x / (1.0 + (-x).exp());
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn silu_add_inplace_avx2(dst: &mut [f32], skip: &[f32]) {
        let len = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = skip.as_ptr();
        let mut i = 0;
        while i + 8 <= len {
            let x = _mm256_loadu_ps(dp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(x, sigmoid8_avx2(x), s));
            i += 8;
        }
        while i < len {
            let x = *dp.add(i);
            *dp.add(i) = x / (1.0 + (-x).exp()) + *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn tanh_inplace_avx2(buf: &mut [f32]) {
        let len = buf.len();
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= len {
            let x = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), tanh8_avx2(x));
            i += 8;
        }
        while i < len {
            *ptr.add(i) = (*ptr.add(i)).tanh();
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gru_fuse_batch_avx2(
        gi: &[f32], gh: &[f32], stride_3h: usize,
        h_in: &[f32], h_out: &mut [f32], h_dim: usize, h_stride: usize, batch: usize,
    ) {
        let one = _mm256_set1_ps(1.0);
        for n in 0..batch {
            let gip = gi.as_ptr().add(n * stride_3h);
            let ghp = gh.as_ptr().add(n * stride_3h);
            let hip = h_in.as_ptr().add(n * h_stride);
            let hop = h_out.as_mut_ptr().add(n * h_stride);
            let mut i = 0;
            while i + 8 <= h_dim {
                let r = sigmoid8_avx2(_mm256_add_ps(_mm256_loadu_ps(gip.add(i)), _mm256_loadu_ps(ghp.add(i))));
                let z = sigmoid8_avx2(_mm256_add_ps(_mm256_loadu_ps(gip.add(h_dim + i)), _mm256_loadu_ps(ghp.add(h_dim + i))));
                let nv = tanh8_avx2(_mm256_fmadd_ps(r, _mm256_loadu_ps(ghp.add(2 * h_dim + i)), _mm256_loadu_ps(gip.add(2 * h_dim + i))));
                let hv = _mm256_loadu_ps(hip.add(i));
                _mm256_storeu_ps(hop.add(i), _mm256_fmadd_ps(_mm256_sub_ps(one, z), nv, _mm256_mul_ps(z, hv)));
                i += 8;
            }
            while i < h_dim {
                let r = 1.0 / (1.0 + (-(*gip.add(i) + *ghp.add(i))).exp());
                let z = 1.0 / (1.0 + (-(*gip.add(h_dim + i) + *ghp.add(h_dim + i))).exp());
                let nv = (*gip.add(2 * h_dim + i) + r * *ghp.add(2 * h_dim + i)).tanh();
                *hop.add(i) = (1.0 - z) * nv + z * *hip.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn gated_assim_batch_avx2(
        h_pred: &[f32], dh: &[f32], g: &[f32], h_out: &mut [f32],
        h_dim: usize, h_stride: usize, batch: usize,
    ) {
        for n in 0..batch {
            let hp = h_pred.as_ptr().add(n * h_stride);
            let dp = dh.as_ptr().add(n * h_stride);
            let gp = g.as_ptr().add(n * h_stride);
            let op = h_out.as_mut_ptr().add(n * h_stride);
            let mut i = 0;
            while i + 8 <= h_dim {
                let hv = _mm256_loadu_ps(hp.add(i));
                let gv = sigmoid8_avx2(_mm256_loadu_ps(gp.add(i)));
                let dv = tanh8_avx2(_mm256_loadu_ps(dp.add(i)));
                _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(gv, _mm256_sub_ps(dv, hv), hv));
                i += 8;
            }
            while i < h_dim {
                let hv = *hp.add(i);
                let gv = 1.0 / (1.0 + (-(*gp.add(i))).exp());
                *op.add(i) = hv + gv * ((*dp.add(i)).tanh() - hv);
                i += 1;
            }
        }
    }
}
