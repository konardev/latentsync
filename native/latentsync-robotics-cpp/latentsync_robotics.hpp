#pragma once
/**
 * LatentSync v5: Zero-Dependency C++17 Edge Runtime for High-DoF Robotic Teleoperation
 *
 * Targets: NVIDIA Jetson Orin AGX (ARM64 NEON / AArch64), bare x86_64 AVX2/AVX-512, embedded Linux/Windows.
 * Features:
 *   - Loads compact ~221 KB binary SLDCW v4 weight pack (fp16 or fp32, zero Python/ONNX deps)
 *   - Bit-exact Wire Protocol v3 Matryoshka encoder/decoder (12B / 8B / 5B + 37B OOD fallback)
 *   - Neural Kalman GRU dynamics core + gated assimilation + calibrated uncertainty head (sigma)
 *   - Zero hot-path heap allocations (all scratch buffers pre-allocated inside RoboticsCodec)
 *   - Exact SE(3) Rodrigues URDF Forward Kinematics for the 19-DoF EOD Quadruped + Arm
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace latentsync {

static constexpr float kRobotDt = 1.0f / 30.0f;
static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kTwoPi = 6.28318530717958647692f;
static constexpr float kWrapPeriodM = 10.24f;
static constexpr uint32_t kNumLods = 3;
static constexpr uint32_t kWindowTaps = 4;

inline float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}
inline float clampf(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
inline float wrap_angle(float a) noexcept {
    float r = std::fmod(a + kPi, kTwoPi);
    if (r < 0.0f) r += kTwoPi;
    return r - kPi;
}

struct WireLodSpec {
    uint32_t lod;
    uint32_t active_dims;
    uint32_t fsq_bits;
    uint32_t x_bits;
    uint32_t y_bits;
    uint32_t yaw_bits;
    uint32_t total_bytes;
};

static constexpr std::array<WireLodSpec, 3> kLodSpecs = {{
    {0, 18, 3, 11, 11, 9, 12},
    {1, 9,  3, 9,  9,  8, 8},
    {2, 4,  3, 6,  6,  5, 5},
}};

struct LinearLayer {
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    std::vector<float> w;  // [out_dim * in_dim]
    std::vector<float> b;  // [out_dim]

    inline void forward(const float* __restrict in, float* __restrict out) const noexcept {
        for (uint32_t o = 0; o < out_dim; ++o) {
            const float* row = w.data() + static_cast<size_t>(o) * in_dim;
            float acc = b[o];
            for (uint32_t i = 0; i < in_dim; ++i) {
                acc += row[i] * in[i];
            }
            out[o] = acc;
        }
    }
};

struct LayerNorm1D {
    uint32_t dim = 0;
    std::vector<float> w;
    std::vector<float> b;

    inline void forward_inplace(float* x) const noexcept {
        float mean = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) mean += x[i];
        mean /= static_cast<float>(dim);
        float var = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) {
            float d = x[i] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(dim) + 1e-5f);
        for (uint32_t i = 0; i < dim; ++i) {
            x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
        }
    }
};

struct DecodedPacket {
    bool is_fallback = false;
    uint32_t lod = 0;
    uint32_t tick_seq = 0;
    float x = 0.0f, y = 0.0f, z = 0.40f;
    float roll = 0.0f, pitch = 0.0f, yaw = 0.0f;
    std::array<float, 3> lin_vel = {0, 0, 0};
    std::array<float, 3> ang_vel = {0, 0, 0};
    std::array<float, 18> z_q = {};
    std::array<float, 32> q_norm = {};
    std::array<float, 8> foot_contacts = {};
};

struct BitReader {
    const uint8_t* data;
    size_t pos = 0;
    inline uint32_t pop(uint32_t nbits) noexcept {
        uint32_t v = 0;
        for (uint32_t i = 0; i < nbits; ++i) {
            uint32_t b = (data[pos >> 3] >> (7u - (pos & 7u))) & 1u;
            v = (v << 1) | b;
            ++pos;
        }
        return v;
    }
};

struct BitWriter {
    uint8_t* out;
    size_t pos = 0;
    inline void push(uint32_t val, uint32_t nbits) noexcept {
        for (int i = static_cast<int>(nbits) - 1; i >= 0; --i) {
            if ((val >> i) & 1u) {
                out[pos >> 3] |= static_cast<uint8_t>(1u << (7u - (pos & 7u)));
            }
            ++pos;
        }
    }
};

inline uint32_t quantize_periodic(float val, float period, uint32_t bits) noexcept {
    uint32_t levels = 1u << bits;
    float m = std::fmod(val, period);
    if (m < 0.0f) m += period;
    uint32_t q = static_cast<uint32_t>(std::floor((m / period) * static_cast<float>(levels) + 0.5f));
    return q % levels;
}

inline float dequantize_periodic_unwrap(uint32_t q, float ref, float period, uint32_t bits) noexcept {
    float mod_val = (static_cast<float>(q) / static_cast<float>(1u << bits)) * period;
    float diff = std::fmod(mod_val - ref + 0.5f * period, period);
    if (diff < 0.0f) diff += period;
    return ref + (diff - 0.5f * period);
}

inline float deq_lin(uint32_t q, float vmin, float vmax, uint32_t bits) noexcept {
    return vmin + (static_cast<float>(q) / static_cast<float>((1u << bits) - 1u)) * (vmax - vmin);
}

inline uint32_t q_lin(float v, float vmin, float vmax, uint32_t bits) noexcept {
    uint32_t levels = (1u << bits) - 1u;
    float u = clampf((v - vmin) / (vmax - vmin), 0.0f, 1.0f);
    return static_cast<uint32_t>(std::lround(u * static_cast<float>(levels)));
}

inline bool unpack_wire_v3(
    const uint8_t* pkt, size_t len, float ref_x, float ref_y,
    uint32_t num_dof, uint32_t num_feet, DecodedPacket& out
) noexcept {
    if (len < 2) return false;
    BitReader br{pkt, 0};
    uint32_t ver = br.pop(2);
    if (ver != 3u) return false;
    out.is_fallback = (br.pop(1) != 0);
    out.lod = br.pop(2);
    out.tick_seq = br.pop(6);

    if (!out.is_fallback) {
        if (out.lod >= kNumLods) return false;
        const auto& spec = kLodSpecs[out.lod];
        if (len < spec.total_bytes) return false;
        out.x = dequantize_periodic_unwrap(br.pop(spec.x_bits), ref_x, kWrapPeriodM, spec.x_bits);
        out.y = dequantize_periodic_unwrap(br.pop(spec.y_bits), ref_y, kWrapPeriodM, spec.y_bits);
        out.yaw = (static_cast<float>(br.pop(spec.yaw_bits)) / static_cast<float>(1u << spec.yaw_bits)) * kTwoPi - kPi;
        out.z_q.fill(0.0f);
        float levels = static_cast<float>((1u << spec.fsq_bits) - 1u);
        for (uint32_t d = 0; d < spec.active_dims; ++d) {
            out.z_q[d] = (static_cast<float>(br.pop(spec.fsq_bits)) / levels) * 2.0f - 1.0f;
        }
        return true;
    } else {
        size_t need = (11 + 32 + 27 + 48 + num_dof * 9 + num_feet + 7) / 8;
        if (len < need) return false;
        out.x = dequantize_periodic_unwrap(br.pop(11), ref_x, kWrapPeriodM, 11);
        out.y = dequantize_periodic_unwrap(br.pop(11), ref_y, kWrapPeriodM, 11);
        out.z = deq_lin(br.pop(10), -0.5f, 2.0f, 10);
        out.roll = deq_lin(br.pop(9), -kPi, kPi, 9);
        out.pitch = deq_lin(br.pop(9), -kPi, kPi, 9);
        out.yaw = (static_cast<float>(br.pop(9)) / 512.0f) * kTwoPi - kPi;
        for (int i = 0; i < 3; ++i) out.lin_vel[i] = deq_lin(br.pop(8), -4.0f, 4.0f, 8);
        for (int i = 0; i < 3; ++i) out.ang_vel[i] = deq_lin(br.pop(8), -6.0f, 6.0f, 8);
        for (uint32_t d = 0; d < num_dof; ++d) out.q_norm[d] = deq_lin(br.pop(9), -1.0f, 1.0f, 9);
        for (uint32_t f = 0; f < num_feet; ++f) out.foot_contacts[f] = static_cast<float>(br.pop(1));
        return true;
    }
}

struct Mat3 {
    float m[9];
};
struct Vec3 {
    float x, y, z;
};

inline Vec3 mat3_mul_vec(const Mat3& r, Vec3 v) noexcept {
    return {
        r.m[0] * v.x + r.m[1] * v.y + r.m[2] * v.z,
        r.m[3] * v.x + r.m[4] * v.y + r.m[5] * v.z,
        r.m[6] * v.x + r.m[7] * v.y + r.m[8] * v.z,
    };
}

inline Mat3 mat3_mul(const Mat3& a, const Mat3& b) noexcept {
    Mat3 c{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            c.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[0 * 3 + j]
                           + a.m[i * 3 + 1] * b.m[1 * 3 + j]
                           + a.m[i * 3 + 2] * b.m[2 * 3 + j];
        }
    }
    return c;
}

inline Mat3 rpy_to_mat3(float roll, float pitch, float yaw) noexcept {
    float cr = std::cos(roll), sr = std::sin(roll);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cy = std::cos(yaw), sy = std::sin(yaw);
    return {{
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp,     cp * sr,                cp * cr,
    }};
}

inline Mat3 axis_rot(int axis_id, float ang) noexcept {
    float c = std::cos(ang), s = std::sin(ang);
    if (axis_id == 0) return {{1, 0, 0, 0, c, -s, 0, s, c}};        // X
    if (axis_id == 1) return {{c, 0, s, 0, 1, 0, -s, 0, c}};        // Y
    return {{c, -s, 0, s, c, 0, 0, 0, 1}};                          // Z
}

// Exact SE(3) Forward Kinematics for canonical `eod_quadruped_arm_19dof.urdf` (zero heap allocs!)
inline Vec3 compute_eod19_ee_world(
    Vec3 base_pos, float roll, float pitch, float yaw, const float* q
) noexcept {
    Mat3 R = rpy_to_mat3(roll, pitch, yaw);
    auto step = [&](Vec3& p, Mat3& r, Vec3 offs, int axis_id, float ang) {
        Vec3 d = mat3_mul_vec(r, offs);
        p = {p.x + d.x, p.y + d.y, p.z + d.z};
        if (axis_id >= 0) r = mat3_mul(r, axis_rot(axis_id, ang));
    };
    Vec3 p = base_pos;
    step(p, R, {0.20f, 0.0f, 0.08f}, 2, q[12]);  // arm_j1_yaw
    step(p, R, {0.0f,  0.0f, 0.06f}, 1, q[13]);  // arm_j2_shoulder
    step(p, R, {0.0f,  0.0f, 0.34f}, 1, q[14]);  // arm_j3_elbow
    step(p, R, {0.30f, 0.0f, 0.0f},  1, q[15]);  // arm_j4_wrist_pitch
    step(p, R, {0.09f, 0.0f, 0.0f},  0, q[16]);  // arm_j5_wrist_roll
    step(p, R, {0.06f, 0.0f, 0.0f},  2, q[17]);  // arm_j6_wrist_yaw
    step(p, R, {0.09f, 0.0f, 0.0f}, -1, 0.0f);   // ee_tool_tip_fixed
    return p;
}

struct RobotPoseOutput {
    std::array<float, 3> base_pos{};
    std::array<float, 3> base_rpy{};
    std::array<float, 3> ee_pos{};
    std::array<float, 3> ee_sigma{};
    float ee_sigma_radius = 0.0f;
    float base_xy_sigma = 0.0f;
    std::vector<float> q;
    std::vector<float> q_sigma;
    std::vector<float> contact_probs;
    float ticks_since_pkt = 0.0f;
};

class RoboticsCodec {
public:
    uint32_t num_dof = 0, num_feet = 0, z_dims = 0, hidden_dim = 0;
    uint32_t enc_h1 = 0, enc_h2 = 0, pose_mid = 0, assim_mid = 0, vel_mid = 0, unc_mid = 0;
    uint32_t frame_feat_dim = 0, window_in_dim = 0, pose_out_dim = 0, unc_out_dim = 0;

    std::vector<float> q_mid, q_half, dq_limit;
    LinearLayer enc_fc1, enc_fc2, enc_out;
    LayerNorm1D enc_ln1, enc_ln2;
    std::vector<float> z_mean, z_var;

    LinearLayer init_h_fc1, init_h_fc2;
    std::vector<float> gru_w_ih, gru_b_ih, gru_w_hh, gru_b_hh;
    LinearLayer vel_fc1, vel_out;
    LinearLayer assim_fc1, assim_delta, assim_gate;
    LinearLayer fb_fc1, fb_delta, fb_gate;
    LinearLayer pose_fc1, pose_fc2, pose_out;
    LinearLayer unc_fc1, unc_base;
    std::vector<float> unc_age_slope;

    // Persistent decoder state (zero hot-path allocs)
    bool initialized = false;
    std::vector<float> h, z_cached, fb_qn_hold, fb_fc_hold;
    std::array<float, 3> lod_oh_cur{1, 0, 0};
    float x_sim = 0, y_sim = 0, yaw_sim = 0;
    float vis_ex = 0, vis_ey = 0, vis_eyaw = 0;
    float ticks_since = 0;
    float fb_w = 0, fb_z_hold = 0.40f, fb_roll_hold = 0, fb_pitch_hold = 0;
    std::array<float, 3> fb_lv_hold{0, 0, 0}, fb_av_hold{0, 0, 0};

    // Pre-allocated scratch buffers
    std::vector<float> s_in, s_mid, s_mid2, s_hpred, s_ih, s_hh, s_pose, s_unc;

    void load_sldcw(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open SLDCW v4 weights: " + path);
        char magic[8];
        f.read(magic, 8);
        if (std::memcmp(magic, "SLDCW\0\x04\0", 8) != 0) {
            throw std::runtime_error("Invalid SLDCW v4 magic header");
        }
        uint32_t hdr[11];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        uint32_t dtype_code = hdr[0];
        num_dof = hdr[1]; num_feet = hdr[2]; z_dims = hdr[3]; hidden_dim = hdr[4];
        enc_h1 = hdr[5]; enc_h2 = hdr[6]; pose_mid = hdr[7]; assim_mid = hdr[8];
        vel_mid = hdr[9]; unc_mid = hdr[10];

        frame_feat_dim = 9 + 2 * num_dof + 3 + num_feet;
        window_in_dim = kWindowTaps * frame_feat_dim;
        pose_out_dim = 3 + num_dof + num_feet;
        unc_out_dim = num_dof + 3 + 1;

        auto read_fp32 = [&](std::vector<float>& dst, size_t n) {
            dst.resize(n);
            f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)));
        };
        auto read_tensor = [&](std::vector<float>& dst, size_t n) {
            dst.resize(n);
            if (dtype_code == 1) {
                std::vector<uint16_t> tmp(n);
                f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
                for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(tmp[i]);
            } else {
                f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)));
            }
        };
        auto read_lin = [&](LinearLayer& l, uint32_t out_d, uint32_t in_d) {
            l.out_dim = out_d; l.in_dim = in_d;
            read_tensor(l.w, static_cast<size_t>(out_d) * in_d);
            read_tensor(l.b, out_d);
        };
        auto read_ln = [&](LayerNorm1D& ln, uint32_t d) {
            ln.dim = d;
            read_tensor(ln.w, d);
            read_tensor(ln.b, d);
        };

        read_fp32(q_mid, num_dof);
        read_fp32(q_half, num_dof);
        read_fp32(dq_limit, num_dof);

        read_lin(enc_fc1, enc_h1, window_in_dim);
        read_ln(enc_ln1, enc_h1);
        read_lin(enc_fc2, enc_h2, enc_h1);
        read_ln(enc_ln2, enc_h2);
        read_lin(enc_out, z_dims, enc_h2);
        read_tensor(z_mean, z_dims);
        read_tensor(z_var, z_dims);

        read_lin(init_h_fc1, hidden_dim, z_dims + kNumLods);
        read_lin(init_h_fc2, hidden_dim, hidden_dim);

        uint32_t gru_in = z_dims + kNumLods + 1;
        read_tensor(gru_w_ih, 3u * hidden_dim * gru_in);
        read_tensor(gru_b_ih, 3u * hidden_dim);
        read_tensor(gru_w_hh, 3u * hidden_dim * hidden_dim);
        read_tensor(gru_b_hh, 3u * hidden_dim);

        read_lin(vel_fc1, vel_mid, hidden_dim);
        read_lin(vel_out, 6, vel_mid);

        read_lin(assim_fc1, assim_mid, hidden_dim + z_dims + kNumLods + 1);
        read_lin(assim_delta, hidden_dim, assim_mid);
        read_lin(assim_gate, hidden_dim, assim_mid);

        read_lin(fb_fc1, assim_mid, hidden_dim + 9 + num_dof + num_feet);
        read_lin(fb_delta, hidden_dim, assim_mid);
        read_lin(fb_gate, hidden_dim, assim_mid);

        read_lin(pose_fc1, pose_mid, hidden_dim + z_dims + 1);
        read_lin(pose_fc2, pose_mid, pose_mid);
        read_lin(pose_out, pose_out_dim, pose_mid);

        read_lin(unc_fc1, unc_mid, hidden_dim + kNumLods + 1);
        read_lin(unc_base, unc_out_dim, unc_mid);
        read_tensor(unc_age_slope, unc_out_dim);
        for (float& v : unc_age_slope) v = softplus(v);

        // Pre-allocate all runtime & scratch buffers once!
        h.assign(hidden_dim, 0.0f);
        z_cached.assign(z_dims, 0.0f);
        fb_qn_hold.assign(num_dof, 0.0f);
        fb_fc_hold.assign(num_feet, 0.0f);
        s_in.resize(std::max<uint32_t>({window_in_dim, hidden_dim + z_dims + kNumLods + 1, hidden_dim + 9 + num_dof + num_feet}));
        s_mid.resize(std::max<uint32_t>({enc_h1, pose_mid, assim_mid, unc_mid, hidden_dim}));
        s_mid2.resize(std::max<uint32_t>({enc_h2, pose_mid, hidden_dim}));
        s_hpred.resize(hidden_dim);
        s_ih.resize(3u * hidden_dim);
        s_hh.resize(3u * hidden_dim);
        s_pose.resize(pose_out_dim);
        s_unc.resize(unc_out_dim);
        initialized = false;
    }

    void reset() noexcept {
        initialized = false;
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(z_cached.begin(), z_cached.end(), 0.0f);
        lod_oh_cur = {1, 0, 0};
        vis_ex = vis_ey = vis_eyaw = 0.0f;
        ticks_since = 0.0f;
        fb_w = 0.0f;
    }

    // Encode a 4-tap causal window [window_in_dim] into raw z + quantized Matryoshka Wire v3 packet
    size_t encode_packet(
        const float* window_feats, uint32_t tick_seq, uint32_t lod,
        float x, float y, float yaw, uint8_t* out_pkt, float* out_z_raw = nullptr
    ) noexcept {
        enc_fc1.forward(window_feats, s_mid.data());
        enc_ln1.forward_inplace(s_mid.data());
        for (uint32_t i = 0; i < enc_h1; ++i) s_mid[i] = silu(s_mid[i]);

        enc_fc2.forward(s_mid.data(), s_mid2.data());
        enc_ln2.forward_inplace(s_mid2.data());
        for (uint32_t i = 0; i < enc_h2; ++i) s_mid2[i] = silu(s_mid2[i]);

        float z_raw[32];
        enc_out.forward(s_mid2.data(), z_raw);
        if (out_z_raw) std::memcpy(out_z_raw, z_raw, z_dims * sizeof(float));

        const auto& spec = kLodSpecs[lod];
        std::memset(out_pkt, 0, spec.total_bytes);
        BitWriter bw{out_pkt, 0};
        bw.push(3u, 2);
        bw.push(0u, 1);
        bw.push(lod, 2);
        bw.push(tick_seq & 0x3Fu, 6);
        bw.push(quantize_periodic(x, kWrapPeriodM, spec.x_bits), spec.x_bits);
        bw.push(quantize_periodic(y, kWrapPeriodM, spec.y_bits), spec.y_bits);
        bw.push(quantize_periodic(yaw + kPi, kTwoPi, spec.yaw_bits), spec.yaw_bits);

        uint32_t levels = (1u << spec.fsq_bits) - 1u;
        for (uint32_t d = 0; d < spec.active_dims; ++d) {
            float u = (std::tanh(z_raw[d]) + 1.0f) * 0.5f;
            uint32_t q = static_cast<uint32_t>(std::lround(clampf(u, 0.0f, 1.0f) * static_cast<float>(levels)));
            bw.push(q, spec.fsq_bits);
        }
        return spec.total_bytes;
    }

    // One 30 Hz operator-side decode tick (pkt == nullptr means packet dropped!)
    void decode_tick(
        const uint8_t* pkt, size_t pkt_len, RobotPoseOutput& out,
        bool smooth_blend = true, float err_decay = 0.45f, float snap_thresh = 0.025f
    ) noexcept {
        if (out.q.size() != num_dof) {
            out.q.resize(num_dof);
            out.q_sigma.resize(num_dof);
            out.contact_probs.resize(num_feet);
        }

        DecodedPacket dp;
        bool arrived = (pkt != nullptr && pkt_len > 0) &&
                       unpack_wire_v3(pkt, pkt_len, x_sim, y_sim, num_dof, num_feet, dp);

        if (!initialized) {
            if (!arrived) return;
            for (uint32_t d = 0; d < z_dims; ++d) z_cached[d] = dp.z_q[d];
            lod_oh_cur = {dp.lod == 0 ? 1.f : 0.f, dp.lod == 1 ? 1.f : 0.f, dp.lod == 2 ? 1.f : 0.f};
            for (uint32_t d = 0; d < z_dims; ++d) s_in[d] = z_cached[d];
            for (uint32_t l = 0; l < kNumLods; ++l) s_in[z_dims + l] = lod_oh_cur[l];
            init_h_fc1.forward(s_in.data(), s_mid.data());
            for (uint32_t i = 0; i < hidden_dim; ++i) s_mid[i] = silu(s_mid[i]);
            init_h_fc2.forward(s_mid.data(), h.data());
            for (uint32_t i = 0; i < hidden_dim; ++i) h[i] = std::tanh(h[i]);

            x_sim = dp.x; y_sim = dp.y; yaw_sim = dp.yaw;
            vis_ex = vis_ey = vis_eyaw = 0.0f;
            ticks_since = 0.0f;
            fb_w = dp.is_fallback ? 1.0f : 0.0f;
            if (dp.is_fallback) {
                assimilate_fallback_inplace(dp);
            }
            initialized = true;
            emit_pose_and_uncertainty(0.0f, x_sim, y_sim, yaw_sim, out);
            return;
        }

        // 1. Advance Neural Kalman GRUCell dynamics prior
        ticks_since += 1.0f;
        float age_norm = clampf(ticks_since / 30.0f, 0.0f, 2.5f);
        uint32_t gru_in = z_dims + kNumLods + 1;
        for (uint32_t d = 0; d < z_dims; ++d) s_in[d] = z_cached[d];
        for (uint32_t l = 0; l < kNumLods; ++l) s_in[z_dims + l] = lod_oh_cur[l];
        s_in[z_dims + kNumLods] = age_norm;

        for (uint32_t g = 0; g < 3u * hidden_dim; ++g) {
            const float* wih = gru_w_ih.data() + static_cast<size_t>(g) * gru_in;
            const float* whh = gru_w_hh.data() + static_cast<size_t>(g) * hidden_dim;
            float ai = gru_b_ih[g], ah = gru_b_hh[g];
            for (uint32_t i = 0; i < gru_in; ++i) ai += wih[i] * s_in[i];
            for (uint32_t i = 0; i < hidden_dim; ++i) ah += whh[i] * h[i];
            s_ih[g] = ai; s_hh[g] = ah;
        }
        for (uint32_t i = 0; i < hidden_dim; ++i) {
            float r = sigmoid(s_ih[i] + s_hh[i]);
            float z = sigmoid(s_ih[hidden_dim + i] + s_hh[hidden_dim + i]);
            float n = std::tanh(s_ih[2 * hidden_dim + i] + r * s_hh[2 * hidden_dim + i]);
            s_hpred[i] = (1.0f - z) * n + z * h[i];
        }

        // 2. Decode velocity & integrate planar base trajectory
        vel_fc1.forward(s_hpred.data(), s_mid.data());
        for (uint32_t i = 0; i < vel_mid; ++i) s_mid[i] = silu(s_mid[i]);
        float vraw[6];
        vel_out.forward(s_mid.data(), vraw);
        float vx = (2.5f * std::tanh(vraw[0] * 0.5f)) * (1.0f - fb_w) + fb_lv_hold[0] * fb_w;
        float vy = (1.8f * std::tanh(vraw[1] * 0.5f)) * (1.0f - fb_w) + fb_lv_hold[1] * fb_w;
        float wz = (4.0f * std::tanh(vraw[5] * 0.4f)) * (1.0f - fb_w) + fb_av_hold[2] * fb_w;

        float yaw_pred = wrap_angle(yaw_sim + wz * kRobotDt);
        float cy = std::cos(yaw_pred), sy = std::sin(yaw_pred);
        float x_pred = x_sim + (vx * cy - vy * sy) * kRobotDt;
        float y_pred = y_sim + (vx * sy + vy * cy) * kRobotDt;

        float x_vis_pre = x_pred + vis_ex * err_decay;
        float y_vis_pre = y_pred + vis_ey * err_decay;
        float yaw_vis_pre = wrap_angle(yaw_pred + vis_eyaw * err_decay);

        // 3. Re-unwrap packet anchor around (x_pred, y_pred) if arrived
        if (arrived) {
            unpack_wire_v3(pkt, pkt_len, x_pred, y_pred, num_dof, num_feet, dp);
            std::array<float, 3> lod_oh_t{dp.lod == 0 ? 1.f : 0.f, dp.lod == 1 ? 1.f : 0.f, dp.lod == 2 ? 1.f : 0.f};
            if (!dp.is_fallback) {
                uint32_t p = 0;
                for (uint32_t i = 0; i < hidden_dim; ++i) s_in[p++] = s_hpred[i];
                for (uint32_t d = 0; d < z_dims; ++d) s_in[p++] = dp.z_q[d];
                for (uint32_t l = 0; l < kNumLods; ++l) s_in[p++] = lod_oh_t[l];
                s_in[p++] = age_norm;
                assim_fc1.forward(s_in.data(), s_mid.data());
                for (uint32_t i = 0; i < assim_mid; ++i) s_mid[i] = silu(s_mid[i]);
                assim_delta.forward(s_mid.data(), s_mid2.data());
                assim_gate.forward(s_mid.data(), s_in.data());
                for (uint32_t i = 0; i < hidden_dim; ++i) {
                    float dh = std::tanh(s_mid2[i]);
                    float g = sigmoid(s_in[i]);
                    h[i] = s_hpred[i] + g * (dh - s_hpred[i]);
                }
                for (uint32_t d = 0; d < z_dims; ++d) z_cached[d] = dp.z_q[d];
                fb_w *= 0.35f;
            } else {
                h = s_hpred;
                assimilate_fallback_inplace(dp);
                fb_w = 1.0f;
            }
            lod_oh_cur = lod_oh_t;
            ticks_since = 0.0f;
            x_sim = dp.x; y_sim = dp.y; yaw_sim = dp.yaw;
            if (smooth_blend) {
                float nex = x_vis_pre - dp.x;
                float ney = y_vis_pre - dp.y;
                float neyaw = wrap_angle(yaw_vis_pre - dp.yaw);
                float em = std::sqrt(nex * nex + ney * ney + 1e-8f);
                float bk = 0.50f * clampf((em - snap_thresh) / 0.20f, 0.0f, 1.0f);
                float yk = 0.50f * clampf((std::fabs(neyaw) - 0.06f) / 0.30f, 0.0f, 1.0f);
                vis_ex = nex * bk; vis_ey = ney * bk; vis_eyaw = neyaw * yk;
            } else {
                vis_ex = vis_ey = vis_eyaw = 0.0f;
            }
        } else {
            h = s_hpred;
            fb_w *= 0.75f;
            x_sim = x_pred; y_sim = y_pred; yaw_sim = yaw_pred;
            vis_ex *= err_decay; vis_ey *= err_decay; vis_eyaw *= err_decay;
        }

        float pose_age_norm = clampf(ticks_since / 30.0f, 0.0f, 2.5f);
        emit_pose_and_uncertainty(pose_age_norm, x_sim + vis_ex, y_sim + vis_ey, wrap_angle(yaw_sim + vis_eyaw), out);
    }

private:
    void assimilate_fallback_inplace(const DecodedPacket& dp) noexcept {
        uint32_t p = 0;
        for (uint32_t i = 0; i < hidden_dim; ++i) s_in[p++] = h[i];
        s_in[p++] = clampf((dp.z - 0.40f) / 0.30f, -2.5f, 2.5f);
        s_in[p++] = clampf(dp.roll / 0.60f, -2.5f, 2.5f);
        s_in[p++] = clampf(dp.pitch / 0.60f, -2.5f, 2.5f);
        for (int i = 0; i < 3; ++i) s_in[p++] = clampf(dp.lin_vel[i] / 2.5f, -2.5f, 2.5f);
        for (int i = 0; i < 3; ++i) s_in[p++] = clampf(dp.ang_vel[i] / 3.0f, -2.5f, 2.5f);
        for (uint32_t d = 0; d < num_dof; ++d) s_in[p++] = dp.q_norm[d];
        for (uint32_t f = 0; f < num_feet; ++f) s_in[p++] = dp.foot_contacts[f];

        fb_fc1.forward(s_in.data(), s_mid.data());
        for (uint32_t i = 0; i < assim_mid; ++i) s_mid[i] = silu(s_mid[i]);
        fb_delta.forward(s_mid.data(), s_mid2.data());
        fb_gate.forward(s_mid.data(), s_in.data());
        for (uint32_t i = 0; i < hidden_dim; ++i) {
            h[i] = h[i] + sigmoid(s_in[i]) * (std::tanh(s_mid2[i]) - h[i]);
        }
        fb_z_hold = dp.z; fb_roll_hold = dp.roll; fb_pitch_hold = dp.pitch;
        fb_lv_hold = dp.lin_vel; fb_av_hold = dp.ang_vel;
        for (uint32_t d = 0; d < num_dof; ++d) fb_qn_hold[d] = dp.q_norm[d];
        for (uint32_t f = 0; f < num_feet; ++f) fb_fc_hold[f] = dp.foot_contacts[f];
    }

    void emit_pose_and_uncertainty(
        float age_norm, float bx, float by, float byaw, RobotPoseOutput& out
    ) noexcept {
        uint32_t p = 0;
        for (uint32_t i = 0; i < hidden_dim; ++i) s_in[p++] = h[i];
        for (uint32_t d = 0; d < z_dims; ++d) s_in[p++] = z_cached[d];
        s_in[p++] = age_norm;

        pose_fc1.forward(s_in.data(), s_mid.data());
        for (uint32_t i = 0; i < pose_mid; ++i) s_mid[i] = silu(s_mid[i]);
        pose_fc2.forward(s_mid.data(), s_mid2.data());
        for (uint32_t i = 0; i < pose_mid; ++i) s_mid2[i] = silu(s_mid2[i]) + s_mid[i];
        pose_out.forward(s_mid2.data(), s_pose.data());

        float bz = (0.40f + 0.35f * std::tanh(s_pose[0])) * (1.0f - fb_w) + fb_z_hold * fb_w;
        float br = (0.85f * std::tanh(s_pose[1])) * (1.0f - fb_w) + fb_roll_hold * fb_w;
        float bp = (0.85f * std::tanh(s_pose[2])) * (1.0f - fb_w) + fb_pitch_hold * fb_w;
        out.base_pos = {bx, by, bz};
        out.base_rpy = {br, bp, byaw};
        for (uint32_t d = 0; d < num_dof; ++d) {
            float qn = std::tanh(s_pose[3 + d]) * (1.0f - fb_w) + fb_qn_hold[d] * fb_w;
            out.q[d] = q_mid[d] + qn * q_half[d];
        }
        for (uint32_t f = 0; f < num_feet; ++f) {
            out.contact_probs[f] = sigmoid(s_pose[3 + num_dof + f]);
        }

        // Uncertainty head
        p = 0;
        for (uint32_t i = 0; i < hidden_dim; ++i) s_in[p++] = h[i];
        for (uint32_t l = 0; l < kNumLods; ++l) s_in[p++] = lod_oh_cur[l];
        s_in[p++] = age_norm;
        unc_fc1.forward(s_in.data(), s_mid.data());
        for (uint32_t i = 0; i < unc_mid; ++i) s_mid[i] = silu(s_mid[i]);
        unc_base.forward(s_mid.data(), s_unc.data());
        for (uint32_t i = 0; i < unc_out_dim; ++i) {
            s_unc[i] = softplus(s_unc[i]) + 1e-3f + unc_age_slope[i] * age_norm;
        }
        for (uint32_t d = 0; d < num_dof; ++d) out.q_sigma[d] = s_unc[d];
        out.ee_sigma = {s_unc[num_dof], s_unc[num_dof + 1], s_unc[num_dof + 2]};
        out.ee_sigma_radius = std::sqrt(
            out.ee_sigma[0] * out.ee_sigma[0] +
            out.ee_sigma[1] * out.ee_sigma[1] +
            out.ee_sigma[2] * out.ee_sigma[2] + 1e-8f
        );
        out.base_xy_sigma = s_unc[num_dof + 3];
        out.ticks_since_pkt = ticks_since;

        if (num_dof == 19) {
            Vec3 ee = compute_eod19_ee_world({bx, by, bz}, br, bp, byaw, out.q.data());
            out.ee_pos = {ee.x, ee.y, ee.z};
        }
    }
};

}  // namespace latentsync
