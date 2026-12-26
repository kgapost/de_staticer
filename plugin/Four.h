// Four numbers at once, on any 64-bit PC (SSE2) or ARM computer (NEON).
#pragma once
#if defined(__aarch64__) || defined(_M_ARM64)
 #include <arm_neon.h>
struct Four
{
    float32x4_t v;
    static Four load (const float* p) { return { vld1q_f32 (p) }; }
    static Four all (float x) { return { vdupq_n_f32 (x) }; }
    void store (float* p) const { vst1q_f32 (p, v); }
    friend Four operator+ (Four a, Four b) { return { vaddq_f32 (a.v, b.v) }; }
    friend Four operator- (Four a, Four b) { return { vsubq_f32 (a.v, b.v) }; }
    friend Four operator* (Four a, Four b) { return { vmulq_f32 (a.v, b.v) }; }
    friend Four operator/ (Four a, Four b) { return { vdivq_f32 (a.v, b.v) }; }
    static Four smaller (Four a, Four b) { return { vminq_f32 (a.v, b.v) }; }
    static Four larger (Four a, Four b) { return { vmaxq_f32 (a.v, b.v) }; }
    static Four rounded (Four a) { return { vcvtq_f32_s32 (vcvtnq_s32_f32 (a.v)) }; }
    static Four powerOfTwo (Four n)
    {
        return { vreinterpretq_f32_s32 (vshlq_n_s32 (vaddq_s32 (vcvtnq_s32_f32 (n.v), vdupq_n_s32 (127)), 23)) };
    }
};
#else
 #include <emmintrin.h>
struct Four
{
    __m128 v;
    static Four load (const float* p) { return { _mm_loadu_ps (p) }; }
    static Four all (float x) { return { _mm_set1_ps (x) }; }
    void store (float* p) const { _mm_storeu_ps (p, v); }
    friend Four operator+ (Four a, Four b) { return { _mm_add_ps (a.v, b.v) }; }
    friend Four operator- (Four a, Four b) { return { _mm_sub_ps (a.v, b.v) }; }
    friend Four operator* (Four a, Four b) { return { _mm_mul_ps (a.v, b.v) }; }
    friend Four operator/ (Four a, Four b) { return { _mm_div_ps (a.v, b.v) }; }
    static Four smaller (Four a, Four b) { return { _mm_min_ps (a.v, b.v) }; }
    static Four larger (Four a, Four b) { return { _mm_max_ps (a.v, b.v) }; }
    static Four rounded (Four a) { return { _mm_cvtepi32_ps (_mm_cvtps_epi32 (a.v)) }; }
    static Four powerOfTwo (Four n)
    {
        return { _mm_castsi128_ps (_mm_slli_epi32 (_mm_add_epi32 (_mm_cvtps_epi32 (n.v), _mm_set1_epi32 (127)), 23)) };
    }
};
#endif
