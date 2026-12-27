//! The few operations on vectors that the attention needs, for each instruction set.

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
    unsafe fn store(self, to: *mut f32);
    unsafe fn splat(x: f32) -> Self;
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn mul(self, other: Self) -> Self;
    /// `self * b + c`.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    /// The largest of each lane, that of `other` where `self` is a NaN.
    unsafe fn max(self, other: Self) -> Self;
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

impl Vector for f32 {
    const LANES: usize = 1;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { *from }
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
