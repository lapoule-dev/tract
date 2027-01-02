//! The attention kernels of [`crate::frame::attention`] for any machine.

use crate::frame::attention::{Head, Sight, attend_with};
use tract_data::prelude::f16;

/// # Safety
/// None: `f32` as a vector of one needs no instruction.
unsafe fn attention_generic_f32(head: &Head<f32>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: as said above.
    unsafe { attend_with::<f32, _>(head, queries, sight, out) }
}

submit_routine!(generic; AttentionF32, Attention, "generic_attention_f32", attention_generic_f32);

/// # Safety
/// None: `f32` as a vector of one needs no instruction.
unsafe fn attention_generic_f16(head: &Head<f16>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: as said above.
    unsafe { attend_with::<f32, _>(head, queries, sight, out) }
}

submit_routine!(generic; AttentionF16, Attention, "generic_attention_f16", attention_generic_f16);
