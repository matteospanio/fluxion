//! Framework-agnostic CUDA DSP kernels via embedded PTX and the CUDA Driver API.
//!
//! `fluxion-dsp-cuda` embeds forward-compatible PTX (`compute_75`, Turing and newer) and loads the
//! NVIDIA CUDA Driver library (`libcuda.so.1` on Unix, `nvcuda.dll` on Windows) dynamically at
//! runtime. It has **zero** dependency on `libtorch`, `libcudart`, or `nvcc` at build time, so a
//! single wheel serves both CPU and CUDA 11/12/13 GPUs.
//!
//! All launch functions accept raw 64-bit device pointers (`CUdeviceptr`) and a raw `CUstream`
//! handle (e.g., `tensor.data_ptr()` and `torch.cuda.current_stream().cuda_stream` in PyTorch, or
//! any other array framework's CUDA allocations).

mod driver;

use std::ffi::c_void;

use fluxion_ops::{
    CompressorParams, ExpanderParams, REVERB_NUM_ALLPASS, REVERB_NUM_COMBS, ReverbDims,
    ReverbParams, compute_reverb_dims,
};

pub use driver::CudaError;

const SCAN_BLOCK_SIZE: usize = 512;
const SEQ_THREADS_PER_BLOCK: u32 = 128;
const DELAY_THREADS_PER_BLOCK: u32 = 256;
const MAX_GRID_Y: usize = 65_535;
const MAX_FUSED_SCAN_SECTIONS: usize = 1 << 29;

/// ABI-matched CUDA parameter struct corresponding to `struct ReverbDims` in `dsp_kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaReverbDims {
    /// Scaled comb delay lengths (8).
    pub comb_len: [i32; REVERB_NUM_COMBS],
    /// Offsets of each comb buffer within a channel's scratch slice.
    pub comb_off: [i32; REVERB_NUM_COMBS],
    /// Scaled all-pass delay lengths (4).
    pub ap_len: [i32; REVERB_NUM_ALLPASS],
    /// Offsets of each all-pass buffer relative to `comb_total`.
    pub ap_off: [i32; REVERB_NUM_ALLPASS],
    /// Total comb samples per channel.
    pub comb_total: i32,
    /// Total scratch samples per channel (`comb_total + sum(ap_len)`).
    pub total: i32,
}

impl From<ReverbDims> for CudaReverbDims {
    fn from(d: ReverbDims) -> Self {
        Self {
            comb_len: d.comb_len.map(|v| v as i32),
            comb_off: d.comb_off.map(|v| v as i32),
            ap_len: d.ap_len.map(|v| v as i32),
            ap_off: d.ap_off.map(|v| v as i32),
            comb_total: d.comb_total as i32,
            total: d.total as i32,
        }
    }
}

/// Returns `true` if the NVIDIA CUDA Driver API is loadable and at least one CUDA device is
/// available on this host.
pub fn cuda_driver_available() -> bool {
    driver::is_driver_available()
}

/// Return the per-channel Freeverb scratch length (in elements) for sample rate `fs`.
pub fn reverb_scratch_len(fs: u32) -> usize {
    compute_reverb_dims(fs).total
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

#[inline]
fn check_non_null(name: &str, ptr: u64) -> Result<(), CudaError> {
    if ptr == 0 {
        return Err(CudaError::InvalidArgument(format!(
            "{name} device pointer must be non-null"
        )));
    }
    Ok(())
}

#[inline]
fn check_grid_y(channels: usize) -> Result<u32, CudaError> {
    if channels > MAX_GRID_Y {
        return Err(CudaError::InvalidArgument(format!(
            "channels ({channels}) exceeds CUDA gridDim.y limit ({MAX_GRID_Y})"
        )));
    }
    Ok(channels as u32)
}

#[inline]
fn blocks_for(n: usize, threads: u32) -> Result<u32, CudaError> {
    let b = n.div_ceil(threads as usize);
    u32::try_from(b).map_err(|_| {
        CudaError::InvalidArgument(format!("grid size ({b}) exceeds 32-bit CUDA gridDim.x"))
    })
}

/// Fused all-`K`-sections sequential DF2T SOS kernel (`f32`), updating `state_ptr` in place.
///
/// # Safety
/// Device pointers must be valid for the active CUDA context on `stream` with sizes:
/// `x_ptr`: `[C, T]`, `sos_dev_ptr`: `[K, 6]`, `state_ptr`: `[K, C, 2]`, `y_ptr`: `[C, T]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_sequential_f32(
    x_ptr: u64,
    sos_dev_ptr: u64,
    state_ptr: u64,
    y_ptr: u64,
    k_sections: usize,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("x", x_ptr)?;
    check_non_null("sos_dev", sos_dev_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y", y_ptr)?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;

    let mut x = x_ptr;
    let mut sos = sos_dev_ptr;
    let mut st = state_ptr;
    let mut y = y_ptr;
    let mut k = k_sections as i64;
    let mut c = channels as i64;
    let mut t = frames as i64;
    let mut params = [
        arg(&mut x),
        arg(&mut sos),
        arg(&mut st),
        arg(&mut y),
        arg(&mut k),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.fused_sos_sequential_f32,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut params,
        )
    }
}

/// Fused all-`K`-sections sequential DF2T SOS kernel (`f64`), updating `state_ptr` in place.
///
/// # Safety
/// Device pointers must be valid for the active CUDA context on `stream` with sizes:
/// `x_ptr`: `[C, T]`, `sos_dev_ptr`: `[K, 6]`, `state_ptr`: `[K, C, 2]`, `y_ptr`: `[C, T]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_sequential_f64(
    x_ptr: u64,
    sos_dev_ptr: u64,
    state_ptr: u64,
    y_ptr: u64,
    k_sections: usize,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("x", x_ptr)?;
    check_non_null("sos_dev", sos_dev_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y", y_ptr)?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;

    let mut x = x_ptr;
    let mut sos = sos_dev_ptr;
    let mut st = state_ptr;
    let mut y = y_ptr;
    let mut k = k_sections as i64;
    let mut c = channels as i64;
    let mut t = frames as i64;
    let mut params = [
        arg(&mut x),
        arg(&mut sos),
        arg(&mut st),
        arg(&mut y),
        arg(&mut k),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.fused_sos_sequential_f64,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut params,
        )
    }
}

/// Single-pass decoupled-look-back DF2T parallel prefix scan over all `K` sections (`f32`).
///
/// `sos_cpu` is a flat host slice of length `K * 6` (`[b0, b1, b2, a0, a1, a2]` per row).
/// Final output lands in `y_a_ptr` when `K` is odd, or `y_b_ptr` when `K` is even.
///
/// # Safety
/// Device pointers must be valid for the active CUDA context on `stream` with sizes:
/// `x_ptr`, `y_a_ptr`, `y_b_ptr` (when `K > 1`): `[C, T]` `f32`;
/// `state_ptr`, `next_state_ptr`: `[K, C, 2]` `f32`;
/// `status_ptr`: `[C * num_blocks]` zeroed `i32`;
/// `aggregate_ptr`, `prefix_ptr`: `[C * num_blocks * 6]` `f32`;
/// `tile_counter_ptr`: `[K * C]` zeroed `i32`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_cascade_scan_f32(
    x_ptr: u64,
    sos_cpu: &[f64],
    state_ptr: u64,
    y_a_ptr: u64,
    y_b_ptr: u64,
    next_state_ptr: u64,
    status_ptr: u64,
    aggregate_ptr: u64,
    prefix_ptr: u64,
    tile_counter_ptr: u64,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if sos_cpu.len() % 6 != 0 {
        return Err(CudaError::InvalidArgument(format!(
            "sos_cpu length ({}) must be a multiple of 6",
            sos_cpu.len()
        )));
    }
    let k_sections = sos_cpu.len() / 6;
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    if k_sections >= MAX_FUSED_SCAN_SECTIONS {
        return Err(CudaError::InvalidArgument(format!(
            "cascade depth ({k_sections}) exceeds epoch-tag range (2^29)"
        )));
    }
    check_non_null("x", x_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y_a", y_a_ptr)?;
    if k_sections > 1 {
        check_non_null("y_b", y_b_ptr)?;
    }
    check_non_null("next_state", next_state_ptr)?;
    check_non_null("status", status_ptr)?;
    check_non_null("aggregate", aggregate_ptr)?;
    check_non_null("prefix", prefix_ptr)?;
    check_non_null("tile_counter", tile_counter_ptr)?;

    let grid_y = check_grid_y(channels)?;
    let num_blocks = frames.div_ceil(SCAN_BLOCK_SIZE);
    let grid_x = u32::try_from(num_blocks).map_err(|_| {
        CudaError::InvalidArgument(format!(
            "num_blocks ({num_blocks}) exceeds 32-bit gridDim.x"
        ))
    })?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let state_stride_bytes = (channels * 2 * std::mem::size_of::<f32>()) as u64;
    let counter_stride_bytes = (channels * std::mem::size_of::<i32>()) as u64;

    let mut section_in = x_ptr;
    for s in 0..k_sections {
        let row = &sos_cpu[s * 6..(s + 1) * 6];
        let a0 = row[3];
        if a0 == 0.0 {
            return Err(CudaError::InvalidArgument(
                "denominator a0 must be non-zero".to_string(),
            ));
        }
        let inv = if a0 == 1.0 { 1.0 } else { 1.0 / a0 };
        let b0_d = row[0] * inv;
        let b1_d = row[1] * inv;
        let b2_d = row[2] * inv;
        let a1_d = row[4] * inv;
        let a2_d = row[5] * inv;
        let c1_d = b1_d - a1_d * b0_d;
        let c2_d = b2_d - a2_d * b0_d;

        let mut x_s = section_in;
        let mut st_s = state_ptr + (s as u64) * state_stride_bytes;
        let mut b0 = b0_d as f32;
        let mut c1 = c1_d as f32;
        let mut c2 = c2_d as f32;
        let mut a1 = a1_d as f32;
        let mut a2 = a2_d as f32;
        let mut y_s = if s % 2 == 0 { y_a_ptr } else { y_b_ptr };
        let mut next_st_s = next_state_ptr + (s as u64) * state_stride_bytes;
        let mut status = status_ptr;
        let mut aggregate = aggregate_ptr;
        let mut prefix = prefix_ptr;
        let mut counter_s = tile_counter_ptr + (s as u64) * counter_stride_bytes;
        let mut epoch = s as i32;
        let mut t = frames as i64;
        let mut nb = num_blocks as i64;

        let mut params = [
            arg(&mut x_s),
            arg(&mut st_s),
            arg(&mut b0),
            arg(&mut c1),
            arg(&mut c2),
            arg(&mut a1),
            arg(&mut a2),
            arg(&mut y_s),
            arg(&mut next_st_s),
            arg(&mut status),
            arg(&mut aggregate),
            arg(&mut prefix),
            arg(&mut counter_s),
            arg(&mut epoch),
            arg(&mut t),
            arg(&mut nb),
        ];
        unsafe {
            api.launch(
                kernels.fused_scan_df2t_f32,
                (grid_x, grid_y, 1),
                (SCAN_BLOCK_SIZE as u32, 1, 1),
                stream,
                &mut params,
            )?;
        }
        section_in = y_s;
    }
    Ok(())
}

/// Single-pass decoupled-look-back DF2T parallel prefix scan over all `K` sections (`f64`).
///
/// # Safety
/// Same buffer layout requirements as [`sos_cascade_scan_f32`], with `f64` element buffers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_cascade_scan_f64(
    x_ptr: u64,
    sos_cpu: &[f64],
    state_ptr: u64,
    y_a_ptr: u64,
    y_b_ptr: u64,
    next_state_ptr: u64,
    status_ptr: u64,
    aggregate_ptr: u64,
    prefix_ptr: u64,
    tile_counter_ptr: u64,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if sos_cpu.len() % 6 != 0 {
        return Err(CudaError::InvalidArgument(format!(
            "sos_cpu length ({}) must be a multiple of 6",
            sos_cpu.len()
        )));
    }
    let k_sections = sos_cpu.len() / 6;
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    if k_sections >= MAX_FUSED_SCAN_SECTIONS {
        return Err(CudaError::InvalidArgument(format!(
            "cascade depth ({k_sections}) exceeds epoch-tag range (2^29)"
        )));
    }
    check_non_null("x", x_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y_a", y_a_ptr)?;
    if k_sections > 1 {
        check_non_null("y_b", y_b_ptr)?;
    }
    check_non_null("next_state", next_state_ptr)?;
    check_non_null("status", status_ptr)?;
    check_non_null("aggregate", aggregate_ptr)?;
    check_non_null("prefix", prefix_ptr)?;
    check_non_null("tile_counter", tile_counter_ptr)?;

    let grid_y = check_grid_y(channels)?;
    let num_blocks = frames.div_ceil(SCAN_BLOCK_SIZE);
    let grid_x = u32::try_from(num_blocks).map_err(|_| {
        CudaError::InvalidArgument(format!(
            "num_blocks ({num_blocks}) exceeds 32-bit gridDim.x"
        ))
    })?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let state_stride_bytes = (channels * 2 * std::mem::size_of::<f64>()) as u64;
    let counter_stride_bytes = (channels * std::mem::size_of::<i32>()) as u64;

    let mut section_in = x_ptr;
    for s in 0..k_sections {
        let row = &sos_cpu[s * 6..(s + 1) * 6];
        let a0 = row[3];
        if a0 == 0.0 {
            return Err(CudaError::InvalidArgument(
                "denominator a0 must be non-zero".to_string(),
            ));
        }
        let inv = if a0 == 1.0 { 1.0 } else { 1.0 / a0 };
        let mut b0 = row[0] * inv;
        let b1 = row[1] * inv;
        let b2 = row[2] * inv;
        let mut a1 = row[4] * inv;
        let mut a2 = row[5] * inv;
        let mut c1 = b1 - a1 * b0;
        let mut c2 = b2 - a2 * b0;

        let mut x_s = section_in;
        let mut st_s = state_ptr + (s as u64) * state_stride_bytes;
        let mut y_s = if s % 2 == 0 { y_a_ptr } else { y_b_ptr };
        let mut next_st_s = next_state_ptr + (s as u64) * state_stride_bytes;
        let mut status = status_ptr;
        let mut aggregate = aggregate_ptr;
        let mut prefix = prefix_ptr;
        let mut counter_s = tile_counter_ptr + (s as u64) * counter_stride_bytes;
        let mut epoch = s as i32;
        let mut t = frames as i64;
        let mut nb = num_blocks as i64;

        let mut params = [
            arg(&mut x_s),
            arg(&mut st_s),
            arg(&mut b0),
            arg(&mut c1),
            arg(&mut c2),
            arg(&mut a1),
            arg(&mut a2),
            arg(&mut y_s),
            arg(&mut next_st_s),
            arg(&mut status),
            arg(&mut aggregate),
            arg(&mut prefix),
            arg(&mut counter_s),
            arg(&mut epoch),
            arg(&mut t),
            arg(&mut nb),
        ];
        unsafe {
            api.launch(
                kernels.fused_scan_df2t_f64,
                (grid_x, grid_y, 1),
                (SCAN_BLOCK_SIZE as u32, 1, 1),
                stream,
                &mut params,
            )?;
        }
        section_in = y_s;
    }
    Ok(())
}

/// 3-phase Blelloch DF2T oracle scan over all `K` sections (`f32`), used for equivalence testing
/// (`TORCHFX_FUSED_SCAN=0`).
///
/// # Safety
/// Device pointers must be valid for the active CUDA context on `stream` with sizes:
/// `x_ptr`, `y_a_ptr`, `y_b_ptr` (when `K > 1`): `[C, T]` `f32`;
/// `state_ptr`, `next_state_ptr`: `[K, C, 2]` `f32`;
/// `block_agg_ptr`: `[C * num_blocks * 6]` `f32`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_cascade_oracle_f32(
    x_ptr: u64,
    sos_cpu: &[f64],
    state_ptr: u64,
    y_a_ptr: u64,
    y_b_ptr: u64,
    next_state_ptr: u64,
    block_agg_ptr: u64,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if sos_cpu.len() % 6 != 0 {
        return Err(CudaError::InvalidArgument(format!(
            "sos_cpu length ({}) must be a multiple of 6",
            sos_cpu.len()
        )));
    }
    let k_sections = sos_cpu.len() / 6;
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("x", x_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y_a", y_a_ptr)?;
    if k_sections > 1 {
        check_non_null("y_b", y_b_ptr)?;
    }
    check_non_null("next_state", next_state_ptr)?;
    check_non_null("block_agg", block_agg_ptr)?;

    let grid_y = check_grid_y(channels)?;
    let num_blocks = frames.div_ceil(SCAN_BLOCK_SIZE);
    let grid_x = u32::try_from(num_blocks).map_err(|_| {
        CudaError::InvalidArgument(format!(
            "num_blocks ({num_blocks}) exceeds 32-bit gridDim.x"
        ))
    })?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let state_stride_bytes = (channels * 2 * std::mem::size_of::<f32>()) as u64;
    let threads_p2 = channels.min(256) as u32;
    let blocks_p2 = blocks_for(channels, threads_p2)?;

    let mut section_in = x_ptr;
    for s in 0..k_sections {
        let row = &sos_cpu[s * 6..(s + 1) * 6];
        let a0 = row[3];
        if a0 == 0.0 {
            return Err(CudaError::InvalidArgument(
                "denominator a0 must be non-zero".to_string(),
            ));
        }
        let inv = if a0 == 1.0 { 1.0 } else { 1.0 / a0 };
        let b0_d = row[0] * inv;
        let b1_d = row[1] * inv;
        let b2_d = row[2] * inv;
        let a1_d = row[4] * inv;
        let a2_d = row[5] * inv;

        let mut x_s = section_in;
        let mut y_s = if s % 2 == 0 { y_a_ptr } else { y_b_ptr };
        let mut agg = block_agg_ptr;
        let mut st_s = state_ptr + (s as u64) * state_stride_bytes;
        let mut next_st_s = next_state_ptr + (s as u64) * state_stride_bytes;
        let mut b0 = b0_d as f32;
        let mut c1 = (b1_d - a1_d * b0_d) as f32;
        let mut c2 = (b2_d - a2_d * b0_d) as f32;
        let mut a1 = a1_d as f32;
        let mut a2 = a2_d as f32;
        let mut t = frames as i64;
        let mut nb = num_blocks as i64;

        let mut params1 = [
            arg(&mut x_s),
            arg(&mut y_s),
            arg(&mut agg),
            arg(&mut st_s),
            arg(&mut next_st_s),
            arg(&mut b0),
            arg(&mut c1),
            arg(&mut c2),
            arg(&mut a1),
            arg(&mut a2),
            arg(&mut t),
            arg(&mut nb),
        ];
        unsafe {
            api.launch(
                kernels.oracle_phase1_df2t_f32,
                (grid_x, grid_y, 1),
                (SCAN_BLOCK_SIZE as u32, 1, 1),
                stream,
                &mut params1,
            )?;
        }

        if num_blocks > 1 {
            let mut c_i64 = channels as i64;
            let mut params2 = [arg(&mut agg), arg(&mut c_i64), arg(&mut nb)];
            unsafe {
                api.launch(
                    kernels.oracle_phase2_df2t_f32,
                    (blocks_p2, 1, 1),
                    (threads_p2, 1, 1),
                    stream,
                    &mut params2,
                )?;
            }

            let mut params3 = [
                arg(&mut x_s),
                arg(&mut y_s),
                arg(&mut agg),
                arg(&mut st_s),
                arg(&mut next_st_s),
                arg(&mut b0),
                arg(&mut c1),
                arg(&mut c2),
                arg(&mut a1),
                arg(&mut a2),
                arg(&mut t),
                arg(&mut nb),
            ];
            unsafe {
                api.launch(
                    kernels.oracle_phase3_df2t_f32,
                    (grid_x, grid_y, 1),
                    (SCAN_BLOCK_SIZE as u32, 1, 1),
                    stream,
                    &mut params3,
                )?;
            }
        }
        section_in = y_s;
    }
    Ok(())
}

/// 3-phase Blelloch DF2T oracle scan over all `K` sections (`f64`).
///
/// # Safety
/// Same buffer layout requirements as [`sos_cascade_oracle_f32`], with `f64` element buffers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sos_cascade_oracle_f64(
    x_ptr: u64,
    sos_cpu: &[f64],
    state_ptr: u64,
    y_a_ptr: u64,
    y_b_ptr: u64,
    next_state_ptr: u64,
    block_agg_ptr: u64,
    channels: usize,
    frames: usize,
    stream: u64,
) -> Result<(), CudaError> {
    if sos_cpu.len() % 6 != 0 {
        return Err(CudaError::InvalidArgument(format!(
            "sos_cpu length ({}) must be a multiple of 6",
            sos_cpu.len()
        )));
    }
    let k_sections = sos_cpu.len() / 6;
    if k_sections == 0 || channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("x", x_ptr)?;
    check_non_null("state", state_ptr)?;
    check_non_null("y_a", y_a_ptr)?;
    if k_sections > 1 {
        check_non_null("y_b", y_b_ptr)?;
    }
    check_non_null("next_state", next_state_ptr)?;
    check_non_null("block_agg", block_agg_ptr)?;

    let grid_y = check_grid_y(channels)?;
    let num_blocks = frames.div_ceil(SCAN_BLOCK_SIZE);
    let grid_x = u32::try_from(num_blocks).map_err(|_| {
        CudaError::InvalidArgument(format!(
            "num_blocks ({num_blocks}) exceeds 32-bit gridDim.x"
        ))
    })?;

    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let state_stride_bytes = (channels * 2 * std::mem::size_of::<f64>()) as u64;
    let threads_p2 = channels.min(256) as u32;
    let blocks_p2 = blocks_for(channels, threads_p2)?;

    let mut section_in = x_ptr;
    for s in 0..k_sections {
        let row = &sos_cpu[s * 6..(s + 1) * 6];
        let a0 = row[3];
        if a0 == 0.0 {
            return Err(CudaError::InvalidArgument(
                "denominator a0 must be non-zero".to_string(),
            ));
        }
        let inv = if a0 == 1.0 { 1.0 } else { 1.0 / a0 };
        let mut b0 = row[0] * inv;
        let b1 = row[1] * inv;
        let b2 = row[2] * inv;
        let mut a1 = row[4] * inv;
        let mut a2 = row[5] * inv;
        let mut c1 = b1 - a1 * b0;
        let mut c2 = b2 - a2 * b0;

        let mut x_s = section_in;
        let mut y_s = if s % 2 == 0 { y_a_ptr } else { y_b_ptr };
        let mut agg = block_agg_ptr;
        let mut st_s = state_ptr + (s as u64) * state_stride_bytes;
        let mut next_st_s = next_state_ptr + (s as u64) * state_stride_bytes;
        let mut t = frames as i64;
        let mut nb = num_blocks as i64;

        let mut params1 = [
            arg(&mut x_s),
            arg(&mut y_s),
            arg(&mut agg),
            arg(&mut st_s),
            arg(&mut next_st_s),
            arg(&mut b0),
            arg(&mut c1),
            arg(&mut c2),
            arg(&mut a1),
            arg(&mut a2),
            arg(&mut t),
            arg(&mut nb),
        ];
        unsafe {
            api.launch(
                kernels.oracle_phase1_df2t_f64,
                (grid_x, grid_y, 1),
                (SCAN_BLOCK_SIZE as u32, 1, 1),
                stream,
                &mut params1,
            )?;
        }

        if num_blocks > 1 {
            let mut c_i64 = channels as i64;
            let mut params2 = [arg(&mut agg), arg(&mut c_i64), arg(&mut nb)];
            unsafe {
                api.launch(
                    kernels.oracle_phase2_df2t_f64,
                    (blocks_p2, 1, 1),
                    (threads_p2, 1, 1),
                    stream,
                    &mut params2,
                )?;
            }

            let mut params3 = [
                arg(&mut x_s),
                arg(&mut y_s),
                arg(&mut agg),
                arg(&mut st_s),
                arg(&mut next_st_s),
                arg(&mut b0),
                arg(&mut c1),
                arg(&mut c2),
                arg(&mut a1),
                arg(&mut a2),
                arg(&mut t),
                arg(&mut nb),
            ];
            unsafe {
                api.launch(
                    kernels.oracle_phase3_df2t_f64,
                    (grid_x, grid_y, 1),
                    (SCAN_BLOCK_SIZE as u32, 1, 1),
                    stream,
                    &mut params3,
                )?;
            }
        }
        section_in = y_s;
    }
    Ok(())
}

/// Feed-forward 1-tap delay line (`f32`).
///
/// # Safety
/// `input_ptr` and `output_ptr` must point to `[C, T]` `f32` buffers valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn delay_line_f32(
    input_ptr: u64,
    output_ptr: u64,
    channels: usize,
    frames: usize,
    delay_samples: usize,
    decay: f64,
    mix: f64,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;

    let grid_x = blocks_for(frames, DELAY_THREADS_PER_BLOCK)?;
    let grid_y = check_grid_y(channels)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut delay = delay_samples as i64;
    let mut coeff = (mix * decay) as f32;
    let mut t = frames as i64;
    let mut params = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut delay),
        arg(&mut coeff),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.delay_line_f32,
            (grid_x, grid_y, 1),
            (DELAY_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut params,
        )
    }
}

/// Feed-forward 1-tap delay line (`f64`).
///
/// # Safety
/// `input_ptr` and `output_ptr` must point to `[C, T]` `f64` buffers valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn delay_line_f64(
    input_ptr: u64,
    output_ptr: u64,
    channels: usize,
    frames: usize,
    delay_samples: usize,
    decay: f64,
    mix: f64,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;

    let grid_x = blocks_for(frames, DELAY_THREADS_PER_BLOCK)?;
    let grid_y = check_grid_y(channels)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut delay = delay_samples as i64;
    let mut coeff = mix * decay;
    let mut t = frames as i64;
    let mut params = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut delay),
        arg(&mut coeff),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.delay_line_f64,
            (grid_x, grid_y, 1),
            (DELAY_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut params,
        )
    }
}

/// Stateful decoupled peak/RMS compressor (`f32`), updating `state_ptr` (`[C, 3]`) in place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f32`; `state_ptr`: `[C, 3]` `f32`, valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn compressor_f32(
    input_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    params: &CompressorParams,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let func = if params.is_rms {
        kernels.compressor_rms_f32
    } else {
        kernels.compressor_peak_f32
    };

    let slope_comp = params.inv_ratio - 1.0;
    let half_knee = 0.5 * params.knee_db;
    let inv_two_knee = if params.knee_db > 0.0 {
        1.0 / (2.0 * params.knee_db)
    } else {
        0.0
    };
    let thr_knee_lo_lin = 10.0_f64.powf((params.threshold_db - half_knee) / 20.0);
    let makeup_lin = 10.0_f64.powf(params.makeup_db / 20.0);

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut threshold_db = params.threshold_db as f32;
    let mut slope_c = slope_comp as f32;
    let mut knee_db = params.knee_db as f32;
    let mut half_k = half_knee as f32;
    let mut inv_2k = inv_two_knee as f32;
    let mut thr_lo = thr_knee_lo_lin as f32;
    let mut makeup_db = params.makeup_db as f32;
    let mut makeup_l = makeup_lin as f32;
    let mut att = params.attack_coeff as f32;
    let mut one_m_att = (1.0 - params.attack_coeff) as f32;
    let mut rel = params.release_coeff as f32;
    let mut rms = params.rms_coeff as f32;
    let mut one_m_rms = (1.0 - params.rms_coeff) as f32;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut st),
        arg(&mut threshold_db),
        arg(&mut slope_c),
        arg(&mut knee_db),
        arg(&mut half_k),
        arg(&mut inv_2k),
        arg(&mut thr_lo),
        arg(&mut makeup_db),
        arg(&mut makeup_l),
        arg(&mut att),
        arg(&mut one_m_att),
        arg(&mut rel),
        arg(&mut rms),
        arg(&mut one_m_rms),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            func,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful decoupled peak/RMS compressor (`f64`), updating `state_ptr` (`[C, 3]`) in place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f64`; `state_ptr`: `[C, 3]` `f64`, valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn compressor_f64(
    input_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    params: &CompressorParams,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let func = if params.is_rms {
        kernels.compressor_rms_f64
    } else {
        kernels.compressor_peak_f64
    };

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut threshold_db = params.threshold_db;
    let mut slope_c = params.inv_ratio - 1.0;
    let mut knee_db = params.knee_db;
    let mut half_k = 0.5 * params.knee_db;
    let mut inv_2k = if params.knee_db > 0.0 {
        1.0 / (2.0 * params.knee_db)
    } else {
        0.0
    };
    let mut thr_lo = 10.0_f64.powf((params.threshold_db - half_k) / 20.0);
    let mut makeup_db = params.makeup_db;
    let mut makeup_l = 10.0_f64.powf(params.makeup_db / 20.0);
    let mut att = params.attack_coeff;
    let mut one_m_att = 1.0 - params.attack_coeff;
    let mut rel = params.release_coeff;
    let mut rms = params.rms_coeff;
    let mut one_m_rms = 1.0 - params.rms_coeff;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut st),
        arg(&mut threshold_db),
        arg(&mut slope_c),
        arg(&mut knee_db),
        arg(&mut half_k),
        arg(&mut inv_2k),
        arg(&mut thr_lo),
        arg(&mut makeup_db),
        arg(&mut makeup_l),
        arg(&mut att),
        arg(&mut one_m_att),
        arg(&mut rel),
        arg(&mut rms),
        arg(&mut one_m_rms),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            func,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful decoupled peak/RMS downward expander / gate (`f32`), updating `state_ptr` in place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f32`; `state_ptr`: `[C, 3]` `f32`, valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn expander_f32(
    input_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    params: &ExpanderParams,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let func = if params.is_rms {
        kernels.expander_rms_f32
    } else {
        kernels.expander_peak_f32
    };

    let half_knee = 0.5 * params.knee_db;
    let inv_two_knee = if params.knee_db > 0.0 {
        1.0 / (2.0 * params.knee_db)
    } else {
        0.0
    };
    let thr_knee_hi_lin = 10.0_f64.powf((params.threshold_db + half_knee) / 20.0);

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut threshold_db = params.threshold_db as f32;
    let mut slope = params.slope as f32;
    let mut knee_db = params.knee_db as f32;
    let mut half_k = half_knee as f32;
    let mut inv_2k = inv_two_knee as f32;
    let mut thr_hi = thr_knee_hi_lin as f32;
    let mut floor_db = params.floor_db as f32;
    let mut att = params.attack_coeff as f32;
    let mut one_m_att = (1.0 - params.attack_coeff) as f32;
    let mut rel = params.release_coeff as f32;
    let mut rms = params.rms_coeff as f32;
    let mut one_m_rms = (1.0 - params.rms_coeff) as f32;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut st),
        arg(&mut threshold_db),
        arg(&mut slope),
        arg(&mut knee_db),
        arg(&mut half_k),
        arg(&mut inv_2k),
        arg(&mut thr_hi),
        arg(&mut floor_db),
        arg(&mut att),
        arg(&mut one_m_att),
        arg(&mut rel),
        arg(&mut rms),
        arg(&mut one_m_rms),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            func,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful decoupled peak/RMS downward expander / gate (`f64`), updating `state_ptr` in place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f64`; `state_ptr`: `[C, 3]` `f64`, valid on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn expander_f64(
    input_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    params: &ExpanderParams,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;
    let func = if params.is_rms {
        kernels.expander_rms_f64
    } else {
        kernels.expander_peak_f64
    };

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut threshold_db = params.threshold_db;
    let mut slope = params.slope;
    let mut knee_db = params.knee_db;
    let mut half_k = 0.5 * params.knee_db;
    let mut inv_2k = if params.knee_db > 0.0 {
        1.0 / (2.0 * params.knee_db)
    } else {
        0.0
    };
    let mut thr_hi = 10.0_f64.powf((params.threshold_db + half_k) / 20.0);
    let mut floor_db = params.floor_db;
    let mut att = params.attack_coeff;
    let mut one_m_att = 1.0 - params.attack_coeff;
    let mut rel = params.release_coeff;
    let mut rms = params.rms_coeff;
    let mut one_m_rms = 1.0 - params.rms_coeff;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut st),
        arg(&mut threshold_db),
        arg(&mut slope),
        arg(&mut knee_db),
        arg(&mut half_k),
        arg(&mut inv_2k),
        arg(&mut thr_hi),
        arg(&mut floor_db),
        arg(&mut att),
        arg(&mut one_m_att),
        arg(&mut rel),
        arg(&mut rms),
        arg(&mut one_m_rms),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            func,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful brick-wall look-ahead limiter (`f32`), updating `state_ptr` (`[C, 1]`) in place.
///
/// # Safety
/// `input_ptr`, `peak_env_ptr`, `output_ptr`: `[C, T]` `f32`; `state_ptr`: `[C, 1]` `f32`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn limiter_f32(
    input_ptr: u64,
    peak_env_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    threshold_lin: f64,
    attack_coeff: f64,
    release_coeff: f64,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("peak_env", peak_env_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut peak = peak_env_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut thr = threshold_lin as f32;
    let mut att = attack_coeff as f32;
    let mut rel = release_coeff as f32;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut peak),
        arg(&mut out),
        arg(&mut st),
        arg(&mut thr),
        arg(&mut att),
        arg(&mut rel),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.limiter_f32,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful brick-wall look-ahead limiter (`f64`), updating `state_ptr` (`[C, 1]`) in place.
///
/// # Safety
/// `input_ptr`, `peak_env_ptr`, `output_ptr`: `[C, T]` `f64`; `state_ptr`: `[C, 1]` `f64`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn limiter_f64(
    input_ptr: u64,
    peak_env_ptr: u64,
    output_ptr: u64,
    state_ptr: u64,
    channels: usize,
    frames: usize,
    threshold_lin: f64,
    attack_coeff: f64,
    release_coeff: f64,
    stream: u64,
) -> Result<(), CudaError> {
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("peak_env", peak_env_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("state", state_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut peak = peak_env_ptr;
    let mut out = output_ptr;
    let mut st = state_ptr;
    let mut thr = threshold_lin;
    let mut att = attack_coeff;
    let mut rel = release_coeff;
    let mut c = channels as i64;
    let mut t = frames as i64;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut peak),
        arg(&mut out),
        arg(&mut st),
        arg(&mut thr),
        arg(&mut att),
        arg(&mut rel),
        arg(&mut c),
        arg(&mut t),
    ];
    unsafe {
        api.launch(
            kernels.limiter_f64,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful Freeverb-style reverb (`f32`), updating `scratch_ptr`, `fstore_ptr`, and `idx_ptr` in
/// place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f32`; `scratch_ptr`: `[C, reverb_scratch_len(fs)]` `f32`;
/// `fstore_ptr`: `[C, 8]` `f32`; `idx_ptr`: `[C, 12]` `i32`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn reverb_f32(
    input_ptr: u64,
    output_ptr: u64,
    scratch_ptr: u64,
    fstore_ptr: u64,
    idx_ptr: u64,
    channels: usize,
    frames: usize,
    params: &ReverbParams,
    stream: u64,
) -> Result<(), CudaError> {
    if params.fs == 0 {
        return Err(CudaError::InvalidArgument(
            "fs must be positive".to_string(),
        ));
    }
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("scratch", scratch_ptr)?;
    check_non_null("fstore", fstore_ptr)?;
    check_non_null("idx", idx_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut scratch = scratch_ptr;
    let mut fstore = fstore_ptr;
    let mut idx = idx_ptr;
    let mut c = channels as i64;
    let mut t = frames as i64;
    let mut dims = CudaReverbDims::from(compute_reverb_dims(params.fs));
    let mut feedback = params.feedback as f32;
    let mut damp = params.damp as f32;
    let mut input_gain = params.input_gain as f32;
    let mut allpass_fb = params.allpass_fb as f32;
    let mut wet = params.wet as f32;
    let mut dry = params.dry as f32;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut scratch),
        arg(&mut fstore),
        arg(&mut idx),
        arg(&mut c),
        arg(&mut t),
        arg(&mut dims),
        arg(&mut feedback),
        arg(&mut damp),
        arg(&mut input_gain),
        arg(&mut allpass_fb),
        arg(&mut wet),
        arg(&mut dry),
    ];
    unsafe {
        api.launch(
            kernels.reverb_f32,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

/// Stateful Freeverb-style reverb (`f64`), updating `scratch_ptr`, `fstore_ptr`, and `idx_ptr` in
/// place.
///
/// # Safety
/// `input_ptr`/`output_ptr`: `[C, T]` `f64`; `scratch_ptr`: `[C, reverb_scratch_len(fs)]` `f64`;
/// `fstore_ptr`: `[C, 8]` `f64`; `idx_ptr`: `[C, 12]` `i32`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn reverb_f64(
    input_ptr: u64,
    output_ptr: u64,
    scratch_ptr: u64,
    fstore_ptr: u64,
    idx_ptr: u64,
    channels: usize,
    frames: usize,
    params: &ReverbParams,
    stream: u64,
) -> Result<(), CudaError> {
    if params.fs == 0 {
        return Err(CudaError::InvalidArgument(
            "fs must be positive".to_string(),
        ));
    }
    if channels == 0 || frames == 0 {
        return Ok(());
    }
    check_non_null("input", input_ptr)?;
    check_non_null("output", output_ptr)?;
    check_non_null("scratch", scratch_ptr)?;
    check_non_null("fstore", fstore_ptr)?;
    check_non_null("idx", idx_ptr)?;

    let blocks = blocks_for(channels, SEQ_THREADS_PER_BLOCK)?;
    let api = driver::driver()?;
    let kernels = api.kernels_for_current_ctx()?;

    let mut inp = input_ptr;
    let mut out = output_ptr;
    let mut scratch = scratch_ptr;
    let mut fstore = fstore_ptr;
    let mut idx = idx_ptr;
    let mut c = channels as i64;
    let mut t = frames as i64;
    let mut dims = CudaReverbDims::from(compute_reverb_dims(params.fs));
    let mut feedback = params.feedback;
    let mut damp = params.damp;
    let mut input_gain = params.input_gain;
    let mut allpass_fb = params.allpass_fb;
    let mut wet = params.wet;
    let mut dry = params.dry;

    let mut kparams = [
        arg(&mut inp),
        arg(&mut out),
        arg(&mut scratch),
        arg(&mut fstore),
        arg(&mut idx),
        arg(&mut c),
        arg(&mut t),
        arg(&mut dims),
        arg(&mut feedback),
        arg(&mut damp),
        arg(&mut input_gain),
        arg(&mut allpass_fb),
        arg(&mut wet),
        arg(&mut dry),
    ];
    unsafe {
        api.launch(
            kernels.reverb_f64,
            (blocks, 1, 1),
            (SEQ_THREADS_PER_BLOCK, 1, 1),
            stream,
            &mut kparams,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{DSP_KERNELS_PTX, KERNEL_NAMES};

    #[test]
    fn embedded_ptx_is_nul_terminated_and_exports_all_kernels() {
        assert!(DSP_KERNELS_PTX.ends_with('\0'));
        assert!(!DSP_KERNELS_PTX[..DSP_KERNELS_PTX.len() - 1].contains('\0'));
        for name in KERNEL_NAMES {
            let needle = format!(".visible .entry {name}(");
            assert!(
                DSP_KERNELS_PTX.contains(&needle),
                "missing PTX entry point {name}"
            );
        }
    }

    #[test]
    fn cuda_reverb_dims_abi_matches_ptx_struct() {
        assert_eq!(std::mem::size_of::<CudaReverbDims>(), 104);
        assert_eq!(std::mem::align_of::<CudaReverbDims>(), 4);
    }

    #[test]
    fn reverb_scratch_len_matches_freeverb_tunings() {
        assert_eq!(reverb_scratch_len(44_100), 12_587);
        // 48 kHz with round() parity:
        let expected_48k: usize = [
            1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617, 556, 441, 341, 225,
        ]
        .into_iter()
        .map(|d| ((d as f64 * 48_000.0 / 44_100.0).round() as usize).max(1))
        .sum();
        assert_eq!(reverb_scratch_len(48_000), expected_48k);
    }

    #[test]
    fn driver_probe_does_not_panic() {
        let _available: bool = cuda_driver_available();
    }
}
