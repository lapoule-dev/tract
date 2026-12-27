//! The attention kernels of [`crate::frame::attention`] for any machine.

use crate::frame::attention::{Head, Sight, attend_with};

/// # Safety
/// None: `f32` as a vector of one needs no instruction.
unsafe fn attention_generic_f32(head: &Head, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    // SAFETY: as said above.
    unsafe { attend_with::<f32>(head, queries, sight, out) }
}

submit_routine!(generic; AttentionF32, Attention, "generic_attention_f32", attention_generic_f32);
