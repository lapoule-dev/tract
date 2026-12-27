//! The few operations on vectors that the attention needs, for each instruction set.

use crate::routines::{Attention, RoutineFactory};
use tract_data::prelude::{Datum, f16};

/// Lanes of the widest vector.
pub const MAX_LANES: usize = 16;

/// A vector of `LANES` f32.
///
/// # Safety
///
/// A method may only be called where its instructions are; `load` and `store` need `LANES` numbers
/// valid behind the pointer, aligned as one number is.
pub trait Vector: Copy {
    const LANES: usize;

    unsafe fn load(from: *const f32) -> Self;
    /// `LANES` numbers of 16 bits.
    unsafe fn load_half(from: *const f16) -> Self;
    unsafe fn store(self, to: *mut f32);
    unsafe fn splat(x: f32) -> Self;
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn mul(self, other: Self) -> Self;
    /// `self * b + c`.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    /// The largest of each lane, that of `other` where `self` is a NaN.
    unsafe fn max(self, other: Self) -> Self;
    /// The high half added to the low one, and so on with the halves of the result.
    unsafe fn sum(self) -> f32;
    unsafe fn largest(self) -> f32;
    /// 2 to the power of the integer in the low bits of each lane.
    unsafe fn power_of_low_bits(self) -> Self;
    /// `self`, with 0 in the lanes where `x` is at most `limit`.
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self;

    #[inline(always)]
    unsafe fn zero() -> Self {
        unsafe { Self::splat(0.) }
    }
}

/// What keys and values are held in. They are computed with as f32.
pub trait Number: Datum + Copy {
    /// # Safety
    /// `V::LANES` numbers have to be there, and the processor has to have the instructions of `V`.
    unsafe fn load<V: Vector>(from: *const Self) -> V;

    /// The kernel of a routine, where it is an attention that reads these numbers.
    fn kernel(routine: &RoutineFactory) -> Option<Attention<Self>>;
}

impl Number for f32 {
    #[inline(always)]
    unsafe fn load<V: Vector>(from: *const f32) -> V {
        unsafe { V::load(from) }
    }

    fn kernel(routine: &RoutineFactory) -> Option<Attention<Self>> {
        match routine {
            RoutineFactory::AttentionF32 { run, .. } => Some(*run),
            _ => None,
        }
    }
}

impl Number for f16 {
    #[inline(always)]
    unsafe fn load<V: Vector>(from: *const f16) -> V {
        unsafe { V::load_half(from) }
    }

    fn kernel(routine: &RoutineFactory) -> Option<Attention<Self>> {
        match routine {
            RoutineFactory::AttentionF16 { run, .. } => Some(*run),
            _ => None,
        }
    }
}

impl Vector for f32 {
    const LANES: usize = 1;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { *from }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { (*from).to_f32() }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { *to = self }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        x
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        self + other
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        self * b + c
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        if self > other { self } else { other }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        self
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        f32::from_bits((self.to_bits() << 23).wrapping_add(127 << 23))
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        if x <= limit { 0. } else { self }
    }
}
