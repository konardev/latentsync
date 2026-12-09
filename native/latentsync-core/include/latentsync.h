#ifndef LATENTSYNC_H
#define LATENTSYNC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLDC_NUM_JOINTS 17
#define SLDC_NUM_BONES  16
#define SLDC_MAX_PACKET_BYTES 64

typedef struct SldcContext SldcContext;

/** Per-entity anatomical rig proportions (sent once on spawn). */
typedef struct {
    float bone_lengths[SLDC_NUM_BONES]; /* Meters for bones 1..16 */
    float leg_len;                      /* Mean leg length (m) for scale normalization */
} SldcRigParams;

/** Server-side per-tick entity kinematic input state. */
typedef struct {
    float root_x;
    float root_z;
    float root_y;
    float root_yaw;
    float v_fwd;
    float v_lat;
    float v_yaw;
    float bone_dirs[SLDC_NUM_BONES * 3]; /* 16 root-yaw-local unit bone vectors */
} SldcFrameState;

/** Client-side per-entity decode input for one simulation tick. */
typedef struct {
    uint32_t entity_id;
    const uint8_t* pkt_data; /* NULL if no packet arrived this tick */
    size_t pkt_len;
} SldcDecodeInput;

/** Client-side reconstructed 17-joint 3D pose output. */
typedef struct {
    float root_x;
    float root_z;
    float root_y;
    float root_yaw;
    float bone_dirs[SLDC_NUM_BONES * 3];
    float joints[SLDC_NUM_JOINTS * 3]; /* World (x, y, z) in meters */
    uint8_t used_fallback;             /* 1 if current frame blended from OOD fallback */
    uint8_t pkt_accepted;              /* 1 if input packet was accepted monotonically */
} SldcPoseOutput;

/** Telemetry counters for network diagnostics. */
typedef struct {
    uint64_t pkts_accepted;
    uint64_t pkts_reordered_rejected;
    uint64_t pkts_duplicate_rejected;
    uint64_t pkts_malformed_rejected;
    uint64_t pkts_fallback_emitted;
    uint64_t pkts_fallback_received;
} SldcStats;

/**
 * Create a codec context from a binary SLDCW v1 weights blob.
 * Pre-allocates all scratch buffers for `max_entities` (zero heap allocations in hot path!).
 */
SldcContext* sldc_context_create(const uint8_t* weights_blob, size_t weights_len, uint32_t max_entities);

/** Destroy codec context and free all memory. */
void sldc_context_destroy(SldcContext* ctx);

/** Configure per-entity anatomical rig lengths (cross-rig generalization). Returns 0 on success. */
int32_t sldc_set_rig(SldcContext* ctx, uint32_t entity_id, const SldcRigParams* rig);

/** Reset encoder/decoder state for an entity (e.g., on spawn or teleport). Returns 0 on success. */
int32_t sldc_reset_entity(SldcContext* ctx, uint32_t entity_id);

/** Enable (1) or disable (0) closed-form analytical Contact-Locked 2-Bone Leg IK (default: enabled). */
int32_t sldc_set_contact_ik(SldcContext* ctx, uint8_t enabled);

/**
 * Encode one server frame into a versioned binary wire packet (23B/15B/10B/7B 4-tier 2-stage
 * residual semantic latent, or 45B OOD octahedral fallback keyframe if local error > fallback_thresh_m).
 * Set fallback_thresh_m <= 0.0f to disable fallback gating.
 * Returns 0 on success; writes packet byte count into *out_len.
 */
int32_t sldc_encode(
    SldcContext* ctx,
    uint32_t entity_id,
    const SldcFrameState* state,
    uint8_t lod,
    float fallback_thresh_m,
    uint16_t tick_seq,
    uint8_t* out_pkt,
    size_t* out_len
);

/**
 * Decode a batch of entities for one simulation tick (SIMD-batched, zero heap allocations).
 * Handles dropped packets (pkt_data == NULL), out-of-order rejection, duplicate rejection,
 * OOD fallback keyframe assimilation, and parameterized 17-joint 3D Forward Kinematics.
 * Returns 0 on success.
 */
int32_t sldc_decode_batch(
    SldcContext* ctx,
    const SldcDecodeInput* inputs,
    size_t count,
    SldcPoseOutput* outputs
);

/** Read monotonic telemetry counters. Returns 0 on success. */
int32_t sldc_get_stats(const SldcContext* ctx, SldcStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* LATENTSYNC_H */
