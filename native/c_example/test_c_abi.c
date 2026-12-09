#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../latentsync-core/include/latentsync.h"

int main(int argc, char** argv) {
    const char* weights_path = (argc > 1) ? argv[1] : "../../artifacts/sldc_v2_prod.sldcw";

    FILE* f = fopen(weights_path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open weights: %s\n", weights_path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* blob = (uint8_t*)malloc((size_t)sz);
    if (fread(blob, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Read failed\n");
        fclose(f);
        free(blob);
        return 1;
    }
    fclose(f);

    SldcContext* ctx = sldc_context_create(blob, (size_t)sz, 16);
    free(blob);
    if (!ctx) {
        fprintf(stderr, "sldc_context_create failed\n");
        return 1;
    }

    /* Set custom tall 1.25x rig on entity 0 (Phase 4 Cross-Rig) */
    SldcRigParams rig;
    float base_lens[SLDC_NUM_BONES] = {
        0.074f, 0.249f, 0.258f, 0.118f,
        0.296f, 0.330f, 0.252f,
        0.296f, 0.330f, 0.252f,
        0.107f, 0.435f, 0.424f,
        0.107f, 0.435f, 0.424f
    };
    for (int i = 0; i < SLDC_NUM_BONES; i++) rig.bone_lengths[i] = base_lens[i] * 1.25f;
    rig.leg_len = 0.859f * 1.25f;
    if (sldc_set_rig(ctx, 0, &rig) != 0) return 2;

    SldcFrameState st;
    memset(&st, 0, sizeof(st));
    st.root_x = 3.0f; st.root_z = -4.0f; st.root_y = 1.10f; st.root_yaw = 0.5f;
    st.v_fwd = 2.8f; st.v_lat = 0.0f; st.v_yaw = 0.3f;
    for (int b = 0; b < SLDC_NUM_BONES; b++) {
        st.bone_dirs[b * 3 + 1] = (b < 4) ? 1.0f : -1.0f;
    }

    uint8_t pkt[SLDC_MAX_PACKET_BYTES];
    size_t pkt_len = sizeof(pkt);
    if (sldc_encode(ctx, 0, &st, 0, 0.12f, 1, pkt, &pkt_len) != 0) return 3;

    SldcDecodeInput inp;
    inp.entity_id = 0;
    inp.pkt_data = pkt;
    inp.pkt_len = pkt_len;
    SldcPoseOutput out;
    if (sldc_decode_batch(ctx, &inp, 1, &out) != 0) return 4;

    /* Test duplicate packet rejection + dropped packet rollout + reset */
    if (sldc_decode_batch(ctx, &inp, 1, &out) != 0) return 5;
    if (out.pkt_accepted != 0) {
        fprintf(stderr, "Expected duplicate seq=1 to be rejected!\n");
        return 6;
    }
    inp.pkt_data = NULL;
    inp.pkt_len = 0;
    if (sldc_decode_batch(ctx, &inp, 1, &out) != 0) return 7;

    /* Verify exact bone length of thigh (joint 11->12, bone index 11) matches custom 1.25x rig! */
    float dx = out.joints[12 * 3 + 0] - out.joints[11 * 3 + 0];
    float dy = out.joints[12 * 3 + 1] - out.joints[11 * 3 + 1];
    float dz = out.joints[12 * 3 + 2] - out.joints[11 * 3 + 2];
    float thigh_len = sqrtf(dx * dx + dy * dy + dz * dz);
    float expected_thigh = rig.bone_lengths[11];

    SldcStats stats;
    sldc_get_stats(ctx, &stats);
    printf("C-ABI Smoke Test PASSED!\n");
    printf("  Encoded pkt_len=%zu bytes | accepted=%llu | dupes_rejected=%llu\n",
           pkt_len, (unsigned long long)stats.pkts_accepted, (unsigned long long)stats.pkts_duplicate_rejected);
    printf("  Cross-Rig 1.25x thigh length: got=%.5fm expected=%.5fm (err=%.2e m)\n",
           thigh_len, expected_thigh, fabsf(thigh_len - expected_thigh));

    if (fabsf(thigh_len - expected_thigh) > 1e-4f) return 8;
    if (sldc_reset_entity(ctx, 0) != 0) return 9;
    sldc_context_destroy(ctx);
    return 0;
}
