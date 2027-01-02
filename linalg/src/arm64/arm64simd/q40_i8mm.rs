//! The weights of [`super::q40_dot`], with SMMLA: two rows by two columns over 8 values of `k` in
//! one instruction, where SDOT does four rows by one column over 4 values.
//!
//! One column has nothing to put besides it, and goes through SDOT, on the same weights.

use super::q40_dot::{FROM_4_BITS, FROM_8_BITS, FROM_Q4_0, weights_of};
use crate::block_quant::q4_0_dot::{run, with_packings};
use crate::block_quant::{Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};

#[cfg(target_arch = "aarch64")]
mod smmla {
    use super::super::q40_dot::sdot::{add_columns, add_sums, block, dot};
    use super::FROM_8_BITS;
    use crate::block_quant::q4_0_dot::activation_block_bytes;
    use std::arch::aarch64::*;

    /// `acc += rows . columns`, two of each: the first row by both columns, then the second. The
    /// intrinsic is not in every rustc we support.
    #[inline(always)]
    unsafe fn product(acc: int32x4_t, rows: int8x16_t, columns: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!(
                ".arch_extension i8mm",
                "smmla {acc:v}.4s, {rows:v}.16b, {columns:v}.16b",
                acc = inout(vreg) acc, rows = in(vreg) rows, columns = in(vreg) columns,
                options(pure, nomem, nostack, preserves_flags)
            )
        }
        acc
    }

    /// The codes of 16 rows by 8 values of `k`, the group `group` of those at `codes`, two rows in
    /// each vector.
    #[inline(always)]
    unsafe fn codes<const FROM: usize>(codes: *const u8, group: usize) -> [int8x16_t; 8] {
        unsafe {
            if FROM == FROM_8_BITS {
                let codes = codes.add(group * 128) as *const i8;
                return std::array::from_fn(|i| vld1q_s8(codes.add(i * 16)));
            }
            let codes = codes.add(group * 64);
            let bytes: [uint8x16_t; 4] = std::array::from_fn(|i| vld1q_u8(codes.add(i * 16)));
            let low = vdupq_n_u8(0xf);
            std::array::from_fn(|i| {
                let bytes = bytes[i % 4];
                vreinterpretq_s8_u8(if i < 4 {
                    vandq_u8(bytes, low)
                } else {
                    vshrq_n_u8::<4>(bytes)
                })
            })
        }
    }

    pub unsafe fn add_blocks_16x1<const FROM: usize>(
        pa: *const u8,
        pb: *const u8,
        blocks: usize,
        ab: &mut [[f32; 1]; 16],
    ) {
        unsafe {
            let ab = ab.as_mut_ptr() as *mut f32;
            let mut acc: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(ab.add(i * 4)));
            for b in 0..blocks {
                let block = block::<FROM>(pa, b);
                let pb = pb.add(b * activation_block_bytes(1));
                // Two sums of each row, side by side.
                let mut sums = [vdupq_n_s32(0); 8];
                for g in 0..4 {
                    let group =
                        vreinterpretq_s8_s64(vld1q_dup_s64(pb.add(8 + g * 8) as *const i64));
                    let codes = codes::<FROM>(block.codes, g);
                    for i in 0..8 {
                        sums[i] = dot(sums[i], codes[i], group);
                    }
                }
                let sums = std::array::from_fn(|i| vpaddq_s32(sums[i * 2], sums[i * 2 + 1]));
                let scale = *(pb as *const f32);
                add_sums::<FROM>(&mut acc, sums, &block, scale, pb.add(4) as *const i32);
            }
            for i in 0..4 {
                vst1q_f32(ab.add(i * 4), acc[i]);
            }
        }
    }

    pub unsafe fn add_blocks_16x4<const FROM: usize>(
        pa: *const u8,
        pb: *const u8,
        blocks: usize,
        ab: &mut [[f32; 4]; 16],
    ) {
        unsafe {
            // By columns, as the sums are.
            let mut acc = [[vdupq_n_f32(0.); 4]; 4];
            for b in 0..blocks {
                let block = block::<FROM>(pa, b);
                let pb = pb.add(b * activation_block_bytes(4));
                let mut sums = [[vdupq_n_s32(0); 2]; 8];
                for g in 0..4 {
                    let columns = pb.add(32 + g * 32) as *const i8;
                    let columns = [vld1q_s8(columns), vld1q_s8(columns.add(16))];
                    let codes = codes::<FROM>(block.codes, g);
                    for i in 0..8 {
                        sums[i][0] = product(sums[i][0], codes[i], columns[0]);
                        sums[i][1] = product(sums[i][1], codes[i], columns[1]);
                    }
                }
                for col in 0..4 {
                    // Of four rows: those of the even columns are first in each pair.
                    let sums = std::array::from_fn(|i| {
                        let (up, down) = (sums[i * 2][col / 2], sums[i * 2 + 1][col / 2]);
                        if col % 2 == 0 { vuzp1q_s32(up, down) } else { vuzp2q_s32(up, down) }
                    });
                    let scale = *(pb as *const f32).add(col);
                    let zero = (pb as *const i32).add(4 + col);
                    add_sums::<FROM>(&mut acc[col], sums, &block, scale, zero);
                }
            }
            add_columns(&acc, ab);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod smmla {
    pub unsafe fn add_blocks_16x1<const FROM: usize>(
        _: *const u8,
        _: *const u8,
        _: usize,
        _: &mut [[f32; 1]; 16],
    ) {
        unreachable!()
    }
    pub unsafe fn add_blocks_16x4<const FROM: usize>(
        _: *const u8,
        _: *const u8,
        _: usize,
        _: &mut [[f32; 4]; 16],
    ) {
        unreachable!()
    }
}

unsafe fn kernel_16x1(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 1>(op, |packing, pa, pb, blocks, _, ab| match weights_of(packing) {
            FROM_Q4_0 => smmla::add_blocks_16x1::<FROM_Q4_0>(pa, pb, blocks, ab),
            FROM_4_BITS => smmla::add_blocks_16x1::<FROM_4_BITS>(pa, pb, blocks, ab),
            _ => smmla::add_blocks_16x1::<FROM_8_BITS>(pa, pb, blocks, ab),
        })
    }
}

unsafe fn kernel_16x4(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 4>(op, |packing, pa, pb, blocks, _, ab| match weights_of(packing) {
            FROM_Q4_0 => smmla::add_blocks_16x4::<FROM_Q4_0>(pa, pb, blocks, ab),
            FROM_4_BITS => smmla::add_blocks_16x4::<FROM_4_BITS>(pa, pb, blocks, ab),
            _ => smmla::add_blocks_16x4::<FROM_8_BITS>(pa, pb, blocks, ab),
        })
    }
}

// Above those with SDOT.
MMMRustKernel!(aarch64; kernel_16x1 => arm64i8mm_mmm_q40_16x1<f32>(16, 1) isa(Aarch64DotProd, Aarch64I8mm)
    packing[1] = q40f32 => |k| with_packings(k, &Q4_0, f32::datum_type(), 8);
    packing[2] = q40f16 => |k| with_packings(k, &Q4_0, f16::datum_type(), 8);
    packing[3] = q41f32 => |k| with_packings(k, &Q4_1, f32::datum_type(), 8);
    packing[4] = q41f16 => |k| with_packings(k, &Q4_1, f16::datum_type(), 8);
    packing[5] = q4kf32 => |k| with_packings(k, &Q4_K, f32::datum_type(), 8);
    packing[6] = q4kf16 => |k| with_packings(k, &Q4_K, f16::datum_type(), 8);
    packing[7] = q5kf32 => |k| with_packings(k, &Q5_K, f32::datum_type(), 8);
    packing[8] = q5kf16 => |k| with_packings(k, &Q5_K, f16::datum_type(), 8);
    packing[9] = q6kf32 => |k| with_packings(k, &Q6_K, f32::datum_type(), 8);
    packing[10] = q6kf16 => |k| with_packings(k, &Q6_K, f16::datum_type(), 8);
    packing[11] = q80f32 => |k| with_packings(k, &Q8_0, f32::datum_type(), 8);
    packing[12] = q80f16 => |k| with_packings(k, &Q8_0, f16::datum_type(), 8);
    boost(|| 1001)
    store(f16)
);

MMMRustKernel!(aarch64; kernel_16x4 => arm64i8mm_mmm_q40_16x4<f32>(16, 4) isa(Aarch64DotProd, Aarch64I8mm)
    packing[1] = q40f32 => |k| with_packings(k, &Q4_0, f32::datum_type(), 8);
    packing[2] = q40f16 => |k| with_packings(k, &Q4_0, f16::datum_type(), 8);
    packing[3] = q41f32 => |k| with_packings(k, &Q4_1, f32::datum_type(), 8);
    packing[4] = q41f16 => |k| with_packings(k, &Q4_1, f16::datum_type(), 8);
    packing[5] = q4kf32 => |k| with_packings(k, &Q4_K, f32::datum_type(), 8);
    packing[6] = q4kf16 => |k| with_packings(k, &Q4_K, f16::datum_type(), 8);
    packing[7] = q5kf32 => |k| with_packings(k, &Q5_K, f32::datum_type(), 8);
    packing[8] = q5kf16 => |k| with_packings(k, &Q5_K, f16::datum_type(), 8);
    packing[9] = q6kf32 => |k| with_packings(k, &Q6_K, f32::datum_type(), 8);
    packing[10] = q6kf16 => |k| with_packings(k, &Q6_K, f16::datum_type(), 8);
    packing[11] = q80f32 => |k| with_packings(k, &Q8_0, f32::datum_type(), 8);
    packing[12] = q80f16 => |k| with_packings(k, &Q8_0, f16::datum_type(), 8);
    boost(|| 1001)
    store(f16)
);
