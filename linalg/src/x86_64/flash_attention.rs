//! The attention kernels of [`crate::frame::attention`], in AVX-512 and in AVX2.

#[cfg(target_arch = "x86_64")]
use crate::frame::attention::attend_with;
#[cfg(target_arch = "x86_64")]
use crate::frame::attention::vector::Vector;
use crate::frame::attention::{Head, Sight};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use tract_data::prelude::f16;

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx512(__m512);

#[cfg(target_arch = "x86_64")]
impl Vector for Avx512 {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Avx512(_mm512_loadu_ps(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { Avx512(_mm512_cvtph_ps(_mm256_loadu_si256(from.cast()))) }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { _mm512_storeu_ps(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Avx512(_mm512_set1_ps(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_add_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_mul_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(_mm512_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_max_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe { _mm512_reduce_add_ps(self.0) }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe { _mm512_reduce_max_ps(self.0) }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = _mm512_slli_epi32::<23>(_mm512_castps_si512(self.0));
            let power = _mm512_add_epi32(power, _mm512_set1_epi32(127 << 23));
            Avx512(_mm512_castsi512_ps(power))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x.0, _mm512_set1_ps(limit));
            Avx512(_mm512_mask_mov_ps(self.0, small, _mm512_setzero_ps()))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2(__m256);

#[cfg(target_arch = "x86_64")]
impl Vector for Avx2 {
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Avx2(_mm256_loadu_ps(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { Avx2(_mm256_cvtph_ps(_mm_loadu_si128(from.cast()))) }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { _mm256_storeu_ps(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Avx2(_mm256_set1_ps(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_add_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_mul_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Avx2(_mm256_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_max_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe {
            let half =
                _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
            _mm_cvtss_f32(_mm_add_ss(half, _mm_movehdup_ps(half)))
        }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe {
            let half =
                _mm_max_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let half = _mm_max_ps(half, _mm_movehl_ps(half, half));
            _mm_cvtss_f32(_mm_max_ss(half, _mm_movehdup_ps(half)))
        }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = _mm256_slli_epi32::<23>(_mm256_castps_si256(self.0));
            let power = _mm256_add_epi32(power, _mm256_set1_epi32(127 << 23));
            Avx2(_mm256_castsi256_ps(power))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = _mm256_cmp_ps::<_CMP_LE_OQ>(x.0, _mm256_set1_ps(limit));
            Avx2(_mm256_andnot_ps(small, self.0))
        }
    }
}

/// # Safety
/// The host must have AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn attention_avx512_f32(head: &Head<f32>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Avx512, _>(head, queries, sight, out) }
}

bail_stub!(x86_64; unsafe fn attention_avx512_f32(&Head<f32>, &[f32], &Sight, &mut [f32]));

submit_routine!(x86_64; AttentionF32, Attention, "x86_64_avx512_attention_f32", attention_avx512_f32, isa(X86_64Avx512f));

/// # Safety
/// The host must have AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn attention_avx512_f16(head: &Head<f16>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Avx512, _>(head, queries, sight, out) }
}

bail_stub!(x86_64; unsafe fn attention_avx512_f16(&Head<f16>, &[f32], &Sight, &mut [f32]));

submit_routine!(x86_64; AttentionF16, Attention, "x86_64_avx512_attention_f16", attention_avx512_f16, isa(X86_64Avx512f));

/// # Safety
/// The host must have AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attention_fma_f32(head: &Head<f32>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Avx2, _>(head, queries, sight, out) }
}

bail_stub!(x86_64; unsafe fn attention_fma_f32(&Head<f32>, &[f32], &Sight, &mut [f32]));

submit_routine!(x86_64; AttentionF32, Attention, "x86_64_fma_attention_f32", attention_fma_f32, isa(X86_64Avx2, X86_64Fma, X86_64F16c));

/// # Safety
/// The host must have AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attention_fma_f16(head: &Head<f16>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Avx2, _>(head, queries, sight, out) }
}

bail_stub!(x86_64; unsafe fn attention_fma_f16(&Head<f16>, &[f32], &Sight, &mut [f32]));

submit_routine!(x86_64; AttentionF16, Attention, "x86_64_fma_attention_f16", attention_fma_f16, isa(X86_64Avx2, X86_64Fma, X86_64F16c));
