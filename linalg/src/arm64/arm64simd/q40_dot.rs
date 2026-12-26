//! Weights in the formats of ggml by activations in 8 bits, with SDOT.
//!
//! Each block of activations has its scale, so blocks of weights keep theirs: nothing is rounded
//! besides the activations, and the formats that packing puts in 8 bits.

use crate::block_quant::q4_0_dot::{F16, F32, run, with_packings};
use crate::block_quant::{Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};

/// Codes in 4 bits around their zero, and a scale for each block.
pub(super) const FROM_Q4_0: usize = 0;
/// Codes in 4 bits, a scale for each block and what their middle is worth.
pub(super) const FROM_4_BITS: usize = 1;
/// Codes in 8 bits, on the scale of their chunk.
pub(super) const FROM_8_BITS: usize = 2;

#[cfg(target_arch = "aarch64")]
pub(super) mod sdot {
    use super::{FROM_4_BITS, FROM_8_BITS, FROM_Q4_0};
    use crate::block_quant::ggml_dot::zeros_block_bytes;
    use crate::block_quant::q4_0_dot::{
        BLOCK, CHUNK, activation_block_bytes, weight_block_bytes, weight_chunks_bytes,
    };
    use std::arch::aarch64::*;

    /// `acc += codes . group`, by lanes of 4. The intrinsic is not in every rustc we support.
    #[inline(always)]
    pub(in super::super) unsafe fn dot(
        acc: int32x4_t,
        codes: int8x16_t,
        group: int8x16_t,
    ) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {codes:v}.16b, {group:v}.16b",
                acc = inout(vreg) acc, codes = in(vreg) codes, group = in(vreg) group,
                options(pure, nomem, nostack, preserves_flags)
            )
        }
        acc
    }

    /// `acc += codes . groups[LANE]`, by lanes of 4.
    #[inline(always)]
    unsafe fn dot_lane<const LANE: i32>(
        acc: int32x4_t,
        codes: int8x16_t,
        groups: int8x16_t,
    ) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {codes:v}.16b, {groups:v}.4b[{lane}]",
                acc = inout(vreg) acc, codes = in(vreg) codes, groups = in(vreg) groups,
                lane = const LANE,
                options(pure, nomem, nostack, preserves_flags)
            )
        }
        acc
    }

    /// The codes of 16 rows by 4 values of `k`, the group `group` of those at `codes`, in the order
    /// of the rows.
    #[inline(always)]
    unsafe fn codes<const FROM: usize>(codes: *const u8, group: usize) -> [int8x16_t; 4] {
        unsafe {
            if FROM == FROM_8_BITS {
                let codes = codes.add(group * 64) as *const i8;
                return std::array::from_fn(|i| vld1q_s8(codes.add(i * 16)));
            }
            let codes = codes.add(group * 32);
            let (a, b) = (vld1q_u8(codes), vld1q_u8(codes.add(16)));
            let low = vdupq_n_u8(0xf);
            [
                vreinterpretq_s8_u8(vandq_u8(a, low)),
                vreinterpretq_s8_u8(vandq_u8(b, low)),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(a)),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(b)),
            ]
        }
    }

    /// The 16 numbers in f16 at `pa`. FCVTL is in the base instruction set.
    #[inline(always)]
    unsafe fn halves(pa: *const u8) -> [float32x4_t; 4] {
        let mut scales = [unsafe { vdupq_n_f32(0.) }; 4];
        for (i, s) in scales.iter_mut().enumerate() {
            unsafe {
                std::arch::asm!(
                    "ldr {s:d}, [{pa}]",
                    "fcvtl {s:v}.4s, {s:v}.4h",
                    s = out(vreg) *s, pa = in(reg) pa.add(i * 8),
                    options(pure, readonly, nostack, preserves_flags)
                )
            }
        }
        scales
    }

    /// A block of 16 rows.
    pub(in super::super) struct Block {
        scales: [float32x4_t; 4],
        /// What code 8 is worth over 8, that sums come with.
        zeros: [float32x4_t; 4],
        pub(in super::super) codes: *const u8,
    }

    /// The block `b` of the panel at `pa`.
    #[inline(always)]
    pub(in super::super) unsafe fn block<const FROM: usize>(pa: *const u8, b: usize) -> Block {
        unsafe {
            let mut zeros = [vdupq_n_f32(0.); 4];
            match FROM {
                FROM_Q4_0 => {
                    let pa = pa.add(b * weight_block_bytes(16));
                    Block { scales: halves(pa), zeros, codes: pa.add(32) }
                }
                FROM_4_BITS => {
                    let pa = pa.add(b * zeros_block_bytes(16));
                    zeros = halves(pa.add(32)).map(|zero| vmulq_n_f32(zero, 0.125));
                    Block { scales: halves(pa), zeros, codes: pa.add(64) }
                }
                _ => {
                    const BLOCKS: usize = CHUNK / BLOCK;
                    let pa = pa.add(weight_chunks_bytes(16, b / BLOCKS * CHUNK));
                    let scales = std::array::from_fn(|i| vld1q_f32((pa as *const f32).add(i * 4)));
                    Block { scales, zeros, codes: pa.add(64 + b % BLOCKS * BLOCK * 16) }
                }
            }
        }
    }

    /// Adds the sums of a block by a column to 16 rows. `zero` is 8 times the sum of the column.
    #[inline(always)]
    pub(in super::super) unsafe fn add_sums<const FROM: usize>(
        acc: &mut [float32x4_t; 4],
        sums: [int32x4_t; 4],
        block: &Block,
        scale: f32,
        zero: *const i32,
    ) {
        unsafe {
            let zero = vld1q_dup_s32(zero);
            let whole = vcvtq_f32_s32(zero);
            for i in 0..4 {
                // Codes in 8 bits have their zero at 0.
                let sum = if FROM == FROM_8_BITS { sums[i] } else { vsubq_s32(sums[i], zero) };
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(sum), vmulq_n_f32(block.scales[i], scale));
                if FROM == FROM_4_BITS {
                    acc[i] = vfmaq_f32(acc[i], whole, vmulq_n_f32(block.zeros[i], scale));
                }
            }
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
                // Two sums of each row, which wait for each other half as often.
                let mut sums = [[vdupq_n_s32(0); 4]; 2];
                for g in 0..4 {
                    for (half, sums) in sums.iter_mut().enumerate() {
                        let g = g * 2 + half;
                        let group =
                            vreinterpretq_s8_s32(vld1q_dup_s32(pb.add(8 + g * 4) as *const i32));
                        let codes = codes::<FROM>(block.codes, g);
                        for i in 0..4 {
                            sums[i] = dot(sums[i], codes[i], group);
                        }
                    }
                }
                let sums = std::array::from_fn(|i| vaddq_s32(sums[0][i], sums[1][i]));
                let scale = *(pb as *const f32);
                add_sums::<FROM>(&mut acc, sums, &block, scale, pb.add(4) as *const i32);
            }
            for i in 0..4 {
                vst1q_f32(ab.add(i * 4), acc[i]);
            }
        }
    }

    /// Adds four columns of 16 rows to the rows of `ab`.
    #[inline(always)]
    pub(in super::super) unsafe fn add_columns(
        acc: &[[float32x4_t; 4]; 4],
        ab: &mut [[f32; 4]; 16],
    ) {
        unsafe {
            let mut by_col = [[0f32; 16]; 4];
            for (col, acc) in by_col.iter_mut().zip(acc) {
                for i in 0..4 {
                    vst1q_f32(col.as_mut_ptr().add(i * 4), acc[i]);
                }
            }
            for (row, ab) in ab.iter_mut().enumerate() {
                for (col, ab) in ab.iter_mut().enumerate() {
                    *ab += by_col[col][row];
                }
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
                let mut sums = [[vdupq_n_s32(0); 4]; 4];
                for g in 0..8 {
                    let groups = vld1q_s8(pb.add(32 + g * 16) as *const i8);
                    let codes = codes::<FROM>(block.codes, g);
                    for i in 0..4 {
                        sums[0][i] = dot_lane::<0>(sums[0][i], codes[i], groups);
                        sums[1][i] = dot_lane::<1>(sums[1][i], codes[i], groups);
                        sums[2][i] = dot_lane::<2>(sums[2][i], codes[i], groups);
                        sums[3][i] = dot_lane::<3>(sums[3][i], codes[i], groups);
                    }
                }
                for col in 0..4 {
                    let scale = *(pb as *const f32).add(col);
                    let zero = (pb as *const i32).add(4 + col);
                    add_sums::<FROM>(&mut acc[col], sums[col], &block, scale, zero);
                }
            }
            add_columns(&acc, ab);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) mod sdot {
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

/// By packing, as the kernels below have them: each format by activations in f32, then in f16.
pub(super) const fn weights_of(packing: usize) -> usize {
    match packing {
        F32 | F16 => FROM_Q4_0,
        3..=6 => FROM_4_BITS,
        _ => FROM_8_BITS,
    }
}

unsafe fn kernel_16x1(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 1>(op, |packing, pa, pb, blocks, _, ab| match weights_of(packing) {
            FROM_Q4_0 => sdot::add_blocks_16x1::<FROM_Q4_0>(pa, pb, blocks, ab),
            FROM_4_BITS => sdot::add_blocks_16x1::<FROM_4_BITS>(pa, pb, blocks, ab),
            _ => sdot::add_blocks_16x1::<FROM_8_BITS>(pa, pb, blocks, ab),
        })
    }
}

unsafe fn kernel_16x4(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 4>(op, |packing, pa, pb, blocks, _, ab| match weights_of(packing) {
            FROM_Q4_0 => sdot::add_blocks_16x4::<FROM_Q4_0>(pa, pb, blocks, ab),
            FROM_4_BITS => sdot::add_blocks_16x4::<FROM_4_BITS>(pa, pb, blocks, ab),
            _ => sdot::add_blocks_16x4::<FROM_8_BITS>(pa, pb, blocks, ab),
        })
    }
}

// Above every kernel that reads these weights as floats, whatever its instruction set.
MMMRustKernel!(aarch64; kernel_16x1 => arm64dot_mmm_q40_16x1<f32>(16, 1) isa(Aarch64DotProd)
    packing[1] = q40f32 => |k| with_packings(k, &Q4_0, f32::datum_type(), 4);
    packing[2] = q40f16 => |k| with_packings(k, &Q4_0, f16::datum_type(), 4);
    packing[3] = q41f32 => |k| with_packings(k, &Q4_1, f32::datum_type(), 4);
    packing[4] = q41f16 => |k| with_packings(k, &Q4_1, f16::datum_type(), 4);
    packing[5] = q4kf32 => |k| with_packings(k, &Q4_K, f32::datum_type(), 4);
    packing[6] = q4kf16 => |k| with_packings(k, &Q4_K, f16::datum_type(), 4);
    packing[7] = q5kf32 => |k| with_packings(k, &Q5_K, f32::datum_type(), 4);
    packing[8] = q5kf16 => |k| with_packings(k, &Q5_K, f16::datum_type(), 4);
    packing[9] = q6kf32 => |k| with_packings(k, &Q6_K, f32::datum_type(), 4);
    packing[10] = q6kf16 => |k| with_packings(k, &Q6_K, f16::datum_type(), 4);
    packing[11] = q80f32 => |k| with_packings(k, &Q8_0, f32::datum_type(), 4);
    packing[12] = q80f16 => |k| with_packings(k, &Q8_0, f16::datum_type(), 4);
    boost(|| 1000)
    store(f16)
);

MMMRustKernel!(aarch64; kernel_16x4 => arm64dot_mmm_q40_16x4<f32>(16, 4) isa(Aarch64DotProd)
    packing[1] = q40f32 => |k| with_packings(k, &Q4_0, f32::datum_type(), 4);
    packing[2] = q40f16 => |k| with_packings(k, &Q4_0, f16::datum_type(), 4);
    packing[3] = q41f32 => |k| with_packings(k, &Q4_1, f32::datum_type(), 4);
    packing[4] = q41f16 => |k| with_packings(k, &Q4_1, f16::datum_type(), 4);
    packing[5] = q4kf32 => |k| with_packings(k, &Q4_K, f32::datum_type(), 4);
    packing[6] = q4kf16 => |k| with_packings(k, &Q4_K, f16::datum_type(), 4);
    packing[7] = q5kf32 => |k| with_packings(k, &Q5_K, f32::datum_type(), 4);
    packing[8] = q5kf16 => |k| with_packings(k, &Q5_K, f16::datum_type(), 4);
    packing[9] = q6kf32 => |k| with_packings(k, &Q6_K, f32::datum_type(), 4);
    packing[10] = q6kf16 => |k| with_packings(k, &Q6_K, f16::datum_type(), 4);
    packing[11] = q80f32 => |k| with_packings(k, &Q8_0, f32::datum_type(), 4);
    packing[12] = q80f16 => |k| with_packings(k, &Q8_0, f16::datum_type(), 4);
    boost(|| 1000)
    store(f16)
);

const _: () = assert!(F32 == 1 && F16 == 2);

#[cfg(all(test, target_arch = "aarch64"))]
mod test {
    use super::*;
    use crate::block_quant::{BlockQuant, PackedBlockQuantFormat};

    #[test]
    fn each_format_has_its_packings() {
        let formats: [&dyn BlockQuant; 6] = [&Q4_0, &Q4_1, &Q4_K, &Q5_K, &Q6_K, &Q8_0];
        for ker in [arm64dot_mmm_q40_16x1.mmm(), arm64dot_mmm_q40_16x4.mmm()] {
            let weights = ker.packings()[1..].iter().map(|(weights, _)| {
                weights.downcast_ref::<PackedBlockQuantFormat>().unwrap().bq.to_string()
            });
            let expected = formats.iter().flat_map(|bq| [bq.to_string(), bq.to_string()]);
            assert_eq!(Vec::from_iter(weights), Vec::from_iter(expected));
        }
    }
}
