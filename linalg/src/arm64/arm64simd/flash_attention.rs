//! The attention kernels of [`crate::frame::attention`], in NEON.

#[cfg(target_arch = "aarch64")]
use crate::frame::attention::attend_with;
#[cfg(target_arch = "aarch64")]
use crate::frame::attention::vector::Vector;
use crate::frame::attention::{Head, Sight};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use tract_data::prelude::f16;

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct Neon(float32x4_t);

#[cfg(target_arch = "aarch64")]
impl Vector for Neon {
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Neon(vld1q_f32(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        // In every processor of 64 bits, but its intrinsic asks for the arithmetic in 16 bits.
        unsafe {
            let wide: float32x4_t;
            std::arch::asm!(
                "ldr {x:d}, [{from}]",
                "fcvtl {x:v}.4s, {x:v}.4h",
                from = in(reg) from,
                x = out(vreg) wide,
                options(pure, readonly, nostack, preserves_flags),
            );
            Neon(wide)
        }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { vst1q_f32(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Neon(vdupq_n_f32(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Neon(vaddq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Neon(vmulq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Neon(vfmaq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Neon(vmaxnmq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe { vaddv_f32(vadd_f32(vget_low_f32(self.0), vget_high_f32(self.0))) }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe { vmaxnmvq_f32(self.0) }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = vshlq_n_s32::<23>(vreinterpretq_s32_f32(self.0));
            Neon(vreinterpretq_f32_s32(vaddq_s32(power, vdupq_n_s32(127 << 23))))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = vcleq_f32(x.0, vdupq_n_f32(limit));
            Neon(vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(self.0), small)))
        }
    }
}

/// # Safety
/// None beyond NEON, which every aarch64 host has.
#[cfg(target_arch = "aarch64")]
unsafe fn attention_neon_f32(head: &Head<f32>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Neon, _>(head, queries, sight, out) }
}

bail_stub!(aarch64; unsafe fn attention_neon_f32(&Head<f32>, &[f32], &Sight, &mut [f32]));

submit_routine!(aarch64; AttentionF32, Attention, "arm64simd_attention_f32", attention_neon_f32);

/// # Safety
/// None beyond NEON, which every aarch64 host has.
#[cfg(target_arch = "aarch64")]
unsafe fn attention_neon_f16(head: &Head<f16>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: the caller vouches for the instructions.
    unsafe { attend_with::<Neon, _>(head, queries, sight, out) }
}

bail_stub!(aarch64; unsafe fn attention_neon_f16(&Head<f16>, &[f32], &Sight, &mut [f32]));

submit_routine!(aarch64; AttentionF16, Attention, "arm64simd_attention_f16", attention_neon_f16);
