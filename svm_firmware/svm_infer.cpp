#include "svm_infer.h"
#include "model_params.h"

#include <cmath>

static inline float dot(const float* a, const float* b, int n) {
    float acc = 0.f;
    for (int i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}
#if MODEL_TYPE == MODEL_TYPE_RFF
static int rff_transform(const float* x, float* z) {
    const float scale = std::sqrt(2.0f / (float)RFF_DIM);
    for (int d = 0; d < RFF_DIM; ++d) {
        const float t = dot(g_rff_W[d], x, N_FEATURES) + g_rff_b[d];
        z[d] = scale * std::cos(t);
    }
    return 0;
}
#endif

int svm_predict_scores(const float* x, float* out_scores) {
    int best_i = 0;
    float best_s = -1e30f;

#if MODEL_TYPE == MODEL_TYPE_LINEAR
    for (int c = 0; c < N_CLASSES; ++c) {
        const float s = dot(g_W[c], x, N_FEATURES) + g_b[c];
        if (out_scores) out_scores[c] = s;
        if (s > best_s) { best_s = s; best_i = c; }
    }

#elif MODEL_TYPE == MODEL_TYPE_RFF
    float z[RFF_DIM];
    rff_transform(x, z);
    for (int c = 0; c < N_CLASSES; ++c) {
        const float s = dot(g_W[c], z, RFF_DIM) + g_b[c];
        if (out_scores) out_scores[c] = s;
        if (s > best_s) { best_s = s; best_i = c; }
    }
#else
#error "Unknown MODEL_TYPE"
#endif

    return best_i;}

int svm_predict_index(const float* x) {
    return svm_predict_scores(x, nullptr);}

int svm_predict_class_id(const float* x) {
    const int idx = svm_predict_index(x);
    return g_class_ids[idx];
}
