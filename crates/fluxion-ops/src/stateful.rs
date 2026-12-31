//! Stateful planar (`[C, T]`) DSP kernels in `f32` and `f64` for streaming and framework
//! backends (e.g. TorchFX).
//!
//! Each kernel operates on contiguous channel-major slices (`input[c * T + n]`) and updates an
//! explicit caller-owned state buffer in place so chunked streaming matches single-shot offline
//! execution bit-for-bit.

use std::collections::VecDeque;

const LOG2_FACTOR_DB_F64: f64 = 6.020_599_913_279_624;
const INV_LOG2_FACTOR_DB_F64: f64 = 0.166_096_404_744_368_12;
const EPS_F64: f64 = 1e-12;

const LOG2_FACTOR_DB_F32: f32 = LOG2_FACTOR_DB_F64 as f32;
const INV_LOG2_FACTOR_DB_F32: f32 = INV_LOG2_FACTOR_DB_F64 as f32;
const EPS_F32: f32 = 1e-12;

/// Number of parallel comb filters in the Freeverb reverb topology.
pub const REVERB_NUM_COMBS: usize = 8;
/// Number of series all-pass filters in the Freeverb reverb topology.
pub const REVERB_NUM_ALLPASS: usize = 4;

const COMB_BASE: [usize; REVERB_NUM_COMBS] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const AP_BASE: [usize; REVERB_NUM_ALLPASS] = [556, 441, 341, 225];

/// Precomputed delay-line lengths and scratch offsets for [`reverb_planar_stateful_f32`] /
/// [`reverb_planar_stateful_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReverbDims {
    /// Scaled comb delay lengths (8).
    pub comb_len: [usize; REVERB_NUM_COMBS],
    /// Offsets of each comb buffer within a channel's scratch slice.
    pub comb_off: [usize; REVERB_NUM_COMBS],
    /// Scaled all-pass delay lengths (4).
    pub ap_len: [usize; REVERB_NUM_ALLPASS],
    /// Offsets of each all-pass buffer relative to `comb_total`.
    pub ap_off: [usize; REVERB_NUM_ALLPASS],
    /// Total comb samples per channel.
    pub comb_total: usize,
    /// Total scratch samples per channel (`comb_total + sum(ap_len)`).
    pub total: usize,
}

/// Compute scaled Freeverb delay lengths and scratch offsets for sample rate `fs`.
pub fn compute_reverb_dims(fs: u32) -> ReverbDims {
    let scale = fs as f64 / 44_100.0;
    let mut comb_len = [0usize; REVERB_NUM_COMBS];
    let mut comb_off = [0usize; REVERB_NUM_COMBS];
    let mut comb_total = 0usize;
    for i in 0..REVERB_NUM_COMBS {
        let len = ((COMB_BASE[i] as f64 * scale).round() as usize).max(1);
        comb_len[i] = len;
        comb_off[i] = comb_total;
        comb_total += len;
    }
    let mut ap_len = [0usize; REVERB_NUM_ALLPASS];
    let mut ap_off = [0usize; REVERB_NUM_ALLPASS];
    let mut ap_total = 0usize;
    for j in 0..REVERB_NUM_ALLPASS {
        let len = ((AP_BASE[j] as f64 * scale).round() as usize).max(1);
        ap_len[j] = len;
        ap_off[j] = ap_total;
        ap_total += len;
    }
    ReverbDims {
        comb_len,
        comb_off,
        ap_len,
        ap_off,
        comb_total,
        total: comb_total + ap_total,
    }
}

/// Parameters for [`compressor_planar_stateful_f32`] and [`compressor_planar_stateful_f64`].
#[derive(Clone, Copy, Debug)]
pub struct CompressorParams {
    /// Threshold in dBFS.
    pub threshold_db: f64,
    /// Reciprocal of compression ratio (`1.0 / ratio`).
    pub inv_ratio: f64,
    /// Soft-knee width in dB (`0.0` for hard knee).
    pub knee_db: f64,
    /// Output makeup gain in dB.
    pub makeup_db: f64,
    /// One-pole attack coefficient (`exp(-1 / (tau_a * fs))`).
    pub attack_coeff: f64,
    /// One-pole release coefficient (`exp(-1 / (tau_r * fs))`).
    pub release_coeff: f64,
    /// One-pole RMS smoothing coefficient.
    pub rms_coeff: f64,
    /// Detector mode: `true` for RMS, `false` for peak.
    pub is_rms: bool,
}

/// Parameters for [`expander_planar_stateful_f32`] and [`expander_planar_stateful_f64`].
#[derive(Clone, Copy, Debug)]
pub struct ExpanderParams {
    /// Threshold in dBFS.
    pub threshold_db: f64,
    /// Expansion slope (`ratio - 1.0`).
    pub slope: f64,
    /// Soft-knee width in dB (`0.0` for hard knee).
    pub knee_db: f64,
    /// Maximum attenuation floor in dB (negative).
    pub floor_db: f64,
    /// One-pole attack coefficient.
    pub attack_coeff: f64,
    /// One-pole release coefficient.
    pub release_coeff: f64,
    /// One-pole RMS smoothing coefficient.
    pub rms_coeff: f64,
    /// Detector mode: `true` for RMS, `false` for peak.
    pub is_rms: bool,
}

/// Parameters for [`limiter_planar_stateful_f32`] and [`limiter_planar_stateful_f64`].
#[derive(Clone, Copy, Debug)]
pub struct LimiterParams {
    /// Linear ceiling amplitude (`10^(threshold_db / 20)`).
    pub threshold_lin: f64,
    /// One-pole attack coefficient.
    pub attack_coeff: f64,
    /// One-pole release coefficient.
    pub release_coeff: f64,
    /// Look-ahead window in samples (ignored when `peak_env` is supplied).
    pub lookahead_samples: usize,
}

/// Parameters for [`reverb_planar_stateful_f32`] and [`reverb_planar_stateful_f64`].
#[derive(Clone, Copy, Debug)]
pub struct ReverbParams {
    /// Sample rate in Hz.
    pub fs: u32,
    /// Comb filter feedback coefficient.
    pub feedback: f64,
    /// Low-pass damping coefficient in the comb feedback loop.
    pub damp: f64,
    /// Input scaling factor before the comb bank.
    pub input_gain: f64,
    /// All-pass feedback coefficient.
    pub allpass_fb: f64,
    /// Wet mix gain.
    pub wet: f64,
    /// Dry mix gain.
    pub dry: f64,
}

/// Stateful planar `[C, T]` decoupled-detector compressor (`f32`).
///
/// `state` has layout `[C, 3]` holding `(y1, yL, ms)` per channel and is updated in place.
pub fn compressor_planar_stateful_f32(
    input: &[f32],
    output: &mut [f32],
    state: &mut [f32],
    channels: usize,
    frames: usize,
    p: &CompressorParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels * 3);
    if channels == 0 || frames == 0 {
        return;
    }

    let threshold_db = p.threshold_db as f32;
    let slope_comp = (p.inv_ratio - 1.0) as f32;
    let knee_db = p.knee_db as f32;
    let half_knee = (0.5 * p.knee_db) as f32;
    let inv_two_knee = if p.knee_db > 0.0 {
        (1.0 / (2.0 * p.knee_db)) as f32
    } else {
        0.0
    };
    let thr_knee_lo_lin = 10.0_f64.powf((p.threshold_db - 0.5 * p.knee_db) / 20.0) as f32;
    let makeup_db = p.makeup_db as f32;
    let makeup_lin = 10.0_f64.powf(p.makeup_db / 20.0) as f32;
    let attack_coeff = p.attack_coeff as f32;
    let one_minus_attack = (1.0 - p.attack_coeff) as f32;
    let release_coeff = p.release_coeff as f32;
    let rms_coeff = p.rms_coeff as f32;
    let one_minus_rms = (1.0 - p.rms_coeff) as f32;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut y1 = state[c * 3];
        let mut yl = state[c * 3 + 1];
        let mut ms = state[c * 3 + 2];

        for n in 0..frames {
            let xn = in_c[n];
            let rect = if p.is_rms {
                ms = rms_coeff * ms + one_minus_rms * xn * xn;
                ms.max(0.0).sqrt()
            } else {
                xn.abs()
            };
            y1 = rect.max(release_coeff * y1);
            yl = attack_coeff * yl + one_minus_attack * y1;

            if yl <= thr_knee_lo_lin {
                out_c[n] = makeup_lin * xn;
                continue;
            }
            let level = LOG2_FACTOR_DB_F32 * yl.max(EPS_F32).log2();
            let over = level - threshold_db;
            let gr_db = if knee_db > 0.0 && over <= half_knee {
                let t = over + half_knee;
                slope_comp * t * t * inv_two_knee
            } else {
                slope_comp * over
            };
            let g = ((gr_db + makeup_db) * INV_LOG2_FACTOR_DB_F32).exp2();
            out_c[n] = g * xn;
        }
        state[c * 3] = y1;
        state[c * 3 + 1] = yl;
        state[c * 3 + 2] = ms;
    }
}

/// Stateful planar `[C, T]` decoupled-detector compressor (`f64`).
///
/// `state` has layout `[C, 3]` holding `(y1, yL, ms)` per channel and is updated in place.
pub fn compressor_planar_stateful_f64(
    input: &[f64],
    output: &mut [f64],
    state: &mut [f64],
    channels: usize,
    frames: usize,
    p: &CompressorParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels * 3);
    if channels == 0 || frames == 0 {
        return;
    }

    let threshold_db = p.threshold_db;
    let slope_comp = p.inv_ratio - 1.0;
    let knee_db = p.knee_db;
    let half_knee = 0.5 * p.knee_db;
    let inv_two_knee = if p.knee_db > 0.0 {
        1.0 / (2.0 * p.knee_db)
    } else {
        0.0
    };
    let thr_knee_lo_lin = 10.0_f64.powf((p.threshold_db - half_knee) / 20.0);
    let makeup_db = p.makeup_db;
    let makeup_lin = 10.0_f64.powf(p.makeup_db / 20.0);
    let attack_coeff = p.attack_coeff;
    let one_minus_attack = 1.0 - p.attack_coeff;
    let release_coeff = p.release_coeff;
    let rms_coeff = p.rms_coeff;
    let one_minus_rms = 1.0 - p.rms_coeff;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut y1 = state[c * 3];
        let mut yl = state[c * 3 + 1];
        let mut ms = state[c * 3 + 2];

        for n in 0..frames {
            let xn = in_c[n];
            let rect = if p.is_rms {
                ms = rms_coeff * ms + one_minus_rms * xn * xn;
                ms.max(0.0).sqrt()
            } else {
                xn.abs()
            };
            y1 = rect.max(release_coeff * y1);
            yl = attack_coeff * yl + one_minus_attack * y1;

            if yl <= thr_knee_lo_lin {
                out_c[n] = makeup_lin * xn;
                continue;
            }
            let level = LOG2_FACTOR_DB_F64 * yl.max(EPS_F64).log2();
            let over = level - threshold_db;
            let gr_db = if knee_db > 0.0 && over <= half_knee {
                let t = over + half_knee;
                slope_comp * t * t * inv_two_knee
            } else {
                slope_comp * over
            };
            let g = ((gr_db + makeup_db) * INV_LOG2_FACTOR_DB_F64).exp2();
            out_c[n] = g * xn;
        }
        state[c * 3] = y1;
        state[c * 3 + 1] = yl;
        state[c * 3 + 2] = ms;
    }
}

/// Stateful planar `[C, T]` decoupled-detector downward expander (`f32`).
///
/// `state` has layout `[C, 3]` holding `(y1, yL, ms)` per channel and is updated in place.
pub fn expander_planar_stateful_f32(
    input: &[f32],
    output: &mut [f32],
    state: &mut [f32],
    channels: usize,
    frames: usize,
    p: &ExpanderParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels * 3);
    if channels == 0 || frames == 0 {
        return;
    }

    let threshold_db = p.threshold_db as f32;
    let slope = p.slope as f32;
    let knee_db = p.knee_db as f32;
    let half_knee = (0.5 * p.knee_db) as f32;
    let inv_two_knee = if p.knee_db > 0.0 {
        (1.0 / (2.0 * p.knee_db)) as f32
    } else {
        0.0
    };
    let thr_knee_hi_lin = 10.0_f64.powf((p.threshold_db + 0.5 * p.knee_db) / 20.0) as f32;
    let floor_db = p.floor_db as f32;
    let attack_coeff = p.attack_coeff as f32;
    let one_minus_attack = (1.0 - p.attack_coeff) as f32;
    let release_coeff = p.release_coeff as f32;
    let rms_coeff = p.rms_coeff as f32;
    let one_minus_rms = (1.0 - p.rms_coeff) as f32;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut y1 = state[c * 3];
        let mut yl = state[c * 3 + 1];
        let mut ms = state[c * 3 + 2];

        for n in 0..frames {
            let xn = in_c[n];
            let rect = if p.is_rms {
                ms = rms_coeff * ms + one_minus_rms * xn * xn;
                ms.max(0.0).sqrt()
            } else {
                xn.abs()
            };
            y1 = rect.max(release_coeff * y1);
            yl = attack_coeff * yl + one_minus_attack * y1;

            if yl >= thr_knee_hi_lin {
                out_c[n] = xn;
                continue;
            }
            let level = LOG2_FACTOR_DB_F32 * yl.max(EPS_F32).log2();
            let over = level - threshold_db;
            let gdb = if knee_db > 0.0 && over >= -half_knee {
                let t = over - half_knee;
                (-slope * t * t * inv_two_knee).max(floor_db)
            } else {
                (slope * over).max(floor_db)
            };
            let g = (gdb * INV_LOG2_FACTOR_DB_F32).exp2();
            out_c[n] = g * xn;
        }
        state[c * 3] = y1;
        state[c * 3 + 1] = yl;
        state[c * 3 + 2] = ms;
    }
}

/// Stateful planar `[C, T]` decoupled-detector downward expander (`f64`).
///
/// `state` has layout `[C, 3]` holding `(y1, yL, ms)` per channel and is updated in place.
pub fn expander_planar_stateful_f64(
    input: &[f64],
    output: &mut [f64],
    state: &mut [f64],
    channels: usize,
    frames: usize,
    p: &ExpanderParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels * 3);
    if channels == 0 || frames == 0 {
        return;
    }

    let threshold_db = p.threshold_db;
    let slope = p.slope;
    let knee_db = p.knee_db;
    let half_knee = 0.5 * p.knee_db;
    let inv_two_knee = if p.knee_db > 0.0 {
        1.0 / (2.0 * p.knee_db)
    } else {
        0.0
    };
    let thr_knee_hi_lin = 10.0_f64.powf((p.threshold_db + half_knee) / 20.0);
    let floor_db = p.floor_db;
    let attack_coeff = p.attack_coeff;
    let one_minus_attack = 1.0 - p.attack_coeff;
    let release_coeff = p.release_coeff;
    let rms_coeff = p.rms_coeff;
    let one_minus_rms = 1.0 - p.rms_coeff;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut y1 = state[c * 3];
        let mut yl = state[c * 3 + 1];
        let mut ms = state[c * 3 + 2];

        for n in 0..frames {
            let xn = in_c[n];
            let rect = if p.is_rms {
                ms = rms_coeff * ms + one_minus_rms * xn * xn;
                ms.max(0.0).sqrt()
            } else {
                xn.abs()
            };
            y1 = rect.max(release_coeff * y1);
            yl = attack_coeff * yl + one_minus_attack * y1;

            if yl >= thr_knee_hi_lin {
                out_c[n] = xn;
                continue;
            }
            let level = LOG2_FACTOR_DB_F64 * yl.max(EPS_F64).log2();
            let over = level - threshold_db;
            let gdb = if knee_db > 0.0 && over >= -half_knee {
                let t = over - half_knee;
                (-slope * t * t * inv_two_knee).max(floor_db)
            } else {
                (slope * over).max(floor_db)
            };
            let g = (gdb * INV_LOG2_FACTOR_DB_F64).exp2();
            out_c[n] = g * xn;
        }
        state[c * 3] = y1;
        state[c * 3 + 1] = yl;
        state[c * 3 + 2] = ms;
    }
}

/// Stateful planar `[C, T]` look-ahead brick-wall limiter (`f32`).
///
/// When `peak_env` is `None`, computes the forward look-ahead peak envelope in O(T) using a
/// monotonic deque. `state` has layout `[C]` holding per-channel gain `g` (initialize to `1.0`).
pub fn limiter_planar_stateful_f32(
    input: &[f32],
    peak_env: Option<&[f32]>,
    output: &mut [f32],
    state: &mut [f32],
    channels: usize,
    frames: usize,
    p: &LimiterParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels);
    if let Some(pe) = peak_env {
        assert_eq!(pe.len(), channels * frames);
    }
    if channels == 0 || frames == 0 {
        return;
    }

    let thr = p.threshold_lin as f32;
    let attack = p.attack_coeff as f32;
    let one_minus_attack = 1.0 - attack;
    let release = p.release_coeff as f32;
    let one_minus_release = 1.0 - release;

    if let Some(pe) = peak_env {
        for c in 0..channels {
            let in_c = &input[c * frames..(c + 1) * frames];
            let peak_c = &pe[c * frames..(c + 1) * frames];
            let out_c = &mut output[c * frames..(c + 1) * frames];
            let mut g = state[c];
            for n in 0..frames {
                let gr = (thr / peak_c[n].max(EPS_F32)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / in_c[n].abs().max(EPS_F32);
                out_c[n] = g.min(clamp) * in_c[n];
            }
            state[c] = g;
        }
        return;
    }

    let mut dq: VecDeque<usize> = VecDeque::new();
    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut g = state[c];
        if p.lookahead_samples == 0 {
            for n in 0..frames {
                let ax = in_c[n].abs();
                let gr = (thr / ax.max(EPS_F32)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / ax.max(EPS_F32);
                out_c[n] = g.min(clamp) * in_c[n];
            }
        } else {
            dq.clear();
            let init_end = (frames - 1).min(p.lookahead_samples);
            for (j, &xj) in in_c.iter().enumerate().take(init_end + 1) {
                let aj = xj.abs();
                while let Some(&back) = dq.back() {
                    if in_c[back].abs() <= aj {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(j);
            }
            for n in 0..frames {
                if n > 0 {
                    if dq.front().is_some_and(|&f| f < n) {
                        dq.pop_front();
                    }
                    let j = n + p.lookahead_samples;
                    if j < frames {
                        let aj = in_c[j].abs();
                        while let Some(&back) = dq.back() {
                            if in_c[back].abs() <= aj {
                                dq.pop_back();
                            } else {
                                break;
                            }
                        }
                        dq.push_back(j);
                    }
                }
                let peak_n = in_c[*dq.front().expect("deque non-empty")].abs();
                let gr = (thr / peak_n.max(EPS_F32)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / in_c[n].abs().max(EPS_F32);
                out_c[n] = g.min(clamp) * in_c[n];
            }
        }
        state[c] = g;
    }
}

/// Stateful planar `[C, T]` look-ahead brick-wall limiter (`f64`).
///
/// When `peak_env` is `None`, computes the forward look-ahead peak envelope in O(T) using a
/// monotonic deque. `state` has layout `[C]` holding per-channel gain `g` (initialize to `1.0`).
pub fn limiter_planar_stateful_f64(
    input: &[f64],
    peak_env: Option<&[f64]>,
    output: &mut [f64],
    state: &mut [f64],
    channels: usize,
    frames: usize,
    p: &LimiterParams,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(state.len(), channels);
    if let Some(pe) = peak_env {
        assert_eq!(pe.len(), channels * frames);
    }
    if channels == 0 || frames == 0 {
        return;
    }

    let thr = p.threshold_lin;
    let attack = p.attack_coeff;
    let one_minus_attack = 1.0 - attack;
    let release = p.release_coeff;
    let one_minus_release = 1.0 - release;

    if let Some(pe) = peak_env {
        for c in 0..channels {
            let in_c = &input[c * frames..(c + 1) * frames];
            let peak_c = &pe[c * frames..(c + 1) * frames];
            let out_c = &mut output[c * frames..(c + 1) * frames];
            let mut g = state[c];
            for n in 0..frames {
                let gr = (thr / peak_c[n].max(EPS_F64)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / in_c[n].abs().max(EPS_F64);
                out_c[n] = g.min(clamp) * in_c[n];
            }
            state[c] = g;
        }
        return;
    }

    let mut dq: VecDeque<usize> = VecDeque::new();
    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let mut g = state[c];
        if p.lookahead_samples == 0 {
            for n in 0..frames {
                let ax = in_c[n].abs();
                let gr = (thr / ax.max(EPS_F64)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / ax.max(EPS_F64);
                out_c[n] = g.min(clamp) * in_c[n];
            }
        } else {
            dq.clear();
            let init_end = (frames - 1).min(p.lookahead_samples);
            for (j, &xj) in in_c.iter().enumerate().take(init_end + 1) {
                let aj = xj.abs();
                while let Some(&back) = dq.back() {
                    if in_c[back].abs() <= aj {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(j);
            }
            for n in 0..frames {
                if n > 0 {
                    if dq.front().is_some_and(|&f| f < n) {
                        dq.pop_front();
                    }
                    let j = n + p.lookahead_samples;
                    if j < frames {
                        let aj = in_c[j].abs();
                        while let Some(&back) = dq.back() {
                            if in_c[back].abs() <= aj {
                                dq.pop_back();
                            } else {
                                break;
                            }
                        }
                        dq.push_back(j);
                    }
                }
                let peak_n = in_c[*dq.front().expect("deque non-empty")].abs();
                let gr = (thr / peak_n.max(EPS_F64)).min(1.0);
                g = if gr < g {
                    attack * g + one_minus_attack * gr
                } else {
                    release * g + one_minus_release * gr
                };
                let clamp = thr / in_c[n].abs().max(EPS_F64);
                out_c[n] = g.min(clamp) * in_c[n];
            }
        }
        state[c] = g;
    }
}

/// Stateful planar `[C, T]` Freeverb reverb (`f32`).
///
/// State buffers are updated in place:
/// - `scratch`: `[C, dims.total]`
/// - `fstore`: `[C, 8]`
/// - `idx`: `[C, 12]` (`i32`, comb indices 0..8 followed by all-pass indices 0..4)
#[allow(clippy::too_many_arguments)]
pub fn reverb_planar_stateful_f32(
    input: &[f32],
    output: &mut [f32],
    scratch: &mut [f32],
    fstore: &mut [f32],
    idx: &mut [i32],
    channels: usize,
    frames: usize,
    p: &ReverbParams,
) {
    let dims = compute_reverb_dims(p.fs);
    let n_idx = REVERB_NUM_COMBS + REVERB_NUM_ALLPASS;
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(scratch.len(), channels * dims.total);
    assert_eq!(fstore.len(), channels * REVERB_NUM_COMBS);
    assert_eq!(idx.len(), channels * n_idx);
    if channels == 0 || frames == 0 {
        return;
    }

    let feedback = p.feedback as f32;
    let damp = p.damp as f32;
    let one_minus_damp = 1.0 - damp;
    let input_gain = p.input_gain as f32;
    let allpass_fb = p.allpass_fb as f32;
    let wet = p.wet as f32;
    let dry = p.dry as f32;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let buf = &mut scratch[c * dims.total..(c + 1) * dims.total];
        let fs_c = &mut fstore[c * REVERB_NUM_COMBS..(c + 1) * REVERB_NUM_COMBS];
        let idx_c = &mut idx[c * n_idx..(c + 1) * n_idx];

        let mut fs_local = [0.0f32; REVERB_NUM_COMBS];
        let mut cidx = [0usize; REVERB_NUM_COMBS];
        let mut aidx = [0usize; REVERB_NUM_ALLPASS];
        for i in 0..REVERB_NUM_COMBS {
            fs_local[i] = fs_c[i];
            let p_i = idx_c[i];
            cidx[i] = if p_i >= 0 && (p_i as usize) < dims.comb_len[i] {
                p_i as usize
            } else {
                0
            };
        }
        for j in 0..REVERB_NUM_ALLPASS {
            let p_j = idx_c[REVERB_NUM_COMBS + j];
            aidx[j] = if p_j >= 0 && (p_j as usize) < dims.ap_len[j] {
                p_j as usize
            } else {
                0
            };
        }

        for n in 0..frames {
            let xn = in_c[n];
            let inp = xn * input_gain;
            let mut acc = 0.0f32;

            for i in 0..REVERB_NUM_COMBS {
                let pos = dims.comb_off[i] + cidx[i];
                let bo = buf[pos];
                fs_local[i] = bo * one_minus_damp + fs_local[i] * damp;
                buf[pos] = inp + fs_local[i] * feedback;
                cidx[i] += 1;
                if cidx[i] >= dims.comb_len[i] {
                    cidx[i] = 0;
                }
                acc += bo;
            }
            for j in 0..REVERB_NUM_ALLPASS {
                let pos = dims.comb_total + dims.ap_off[j] + aidx[j];
                let bo = buf[pos];
                buf[pos] = acc + bo * allpass_fb;
                acc = bo - acc;
                aidx[j] += 1;
                if aidx[j] >= dims.ap_len[j] {
                    aidx[j] = 0;
                }
            }
            out_c[n] = xn * dry + acc * wet;
        }

        for i in 0..REVERB_NUM_COMBS {
            fs_c[i] = fs_local[i];
            idx_c[i] = cidx[i] as i32;
        }
        for j in 0..REVERB_NUM_ALLPASS {
            idx_c[REVERB_NUM_COMBS + j] = aidx[j] as i32;
        }
    }
}

/// Stateful planar `[C, T]` Freeverb reverb (`f64`).
///
/// State buffers are updated in place:
/// - `scratch`: `[C, dims.total]`
/// - `fstore`: `[C, 8]`
/// - `idx`: `[C, 12]` (`i32`)
#[allow(clippy::too_many_arguments)]
pub fn reverb_planar_stateful_f64(
    input: &[f64],
    output: &mut [f64],
    scratch: &mut [f64],
    fstore: &mut [f64],
    idx: &mut [i32],
    channels: usize,
    frames: usize,
    p: &ReverbParams,
) {
    let dims = compute_reverb_dims(p.fs);
    let n_idx = REVERB_NUM_COMBS + REVERB_NUM_ALLPASS;
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    assert_eq!(scratch.len(), channels * dims.total);
    assert_eq!(fstore.len(), channels * REVERB_NUM_COMBS);
    assert_eq!(idx.len(), channels * n_idx);
    if channels == 0 || frames == 0 {
        return;
    }

    let feedback = p.feedback;
    let damp = p.damp;
    let one_minus_damp = 1.0 - damp;
    let input_gain = p.input_gain;
    let allpass_fb = p.allpass_fb;
    let wet = p.wet;
    let dry = p.dry;

    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        let buf = &mut scratch[c * dims.total..(c + 1) * dims.total];
        let fs_c = &mut fstore[c * REVERB_NUM_COMBS..(c + 1) * REVERB_NUM_COMBS];
        let idx_c = &mut idx[c * n_idx..(c + 1) * n_idx];

        let mut fs_local = [0.0f64; REVERB_NUM_COMBS];
        let mut cidx = [0usize; REVERB_NUM_COMBS];
        let mut aidx = [0usize; REVERB_NUM_ALLPASS];
        for i in 0..REVERB_NUM_COMBS {
            fs_local[i] = fs_c[i];
            let p_i = idx_c[i];
            cidx[i] = if p_i >= 0 && (p_i as usize) < dims.comb_len[i] {
                p_i as usize
            } else {
                0
            };
        }
        for j in 0..REVERB_NUM_ALLPASS {
            let p_j = idx_c[REVERB_NUM_COMBS + j];
            aidx[j] = if p_j >= 0 && (p_j as usize) < dims.ap_len[j] {
                p_j as usize
            } else {
                0
            };
        }

        for n in 0..frames {
            let xn = in_c[n];
            let inp = xn * input_gain;
            let mut acc = 0.0f64;

            for i in 0..REVERB_NUM_COMBS {
                let pos = dims.comb_off[i] + cidx[i];
                let bo = buf[pos];
                fs_local[i] = bo * one_minus_damp + fs_local[i] * damp;
                buf[pos] = inp + fs_local[i] * feedback;
                cidx[i] += 1;
                if cidx[i] >= dims.comb_len[i] {
                    cidx[i] = 0;
                }
                acc += bo;
            }
            for j in 0..REVERB_NUM_ALLPASS {
                let pos = dims.comb_total + dims.ap_off[j] + aidx[j];
                let bo = buf[pos];
                buf[pos] = acc + bo * allpass_fb;
                acc = bo - acc;
                aidx[j] += 1;
                if aidx[j] >= dims.ap_len[j] {
                    aidx[j] = 0;
                }
            }
            out_c[n] = xn * dry + acc * wet;
        }

        for i in 0..REVERB_NUM_COMBS {
            fs_c[i] = fs_local[i];
            idx_c[i] = cidx[i] as i32;
        }
        for j in 0..REVERB_NUM_ALLPASS {
            idx_c[REVERB_NUM_COMBS + j] = aidx[j] as i32;
        }
    }
}

/// Planar `[C, T]` feed-forward delay line (`f32`): `y[n] = x[n] + mix * decay * x[n - d]`.
pub fn delay_line_planar_f32(
    input: &[f32],
    output: &mut [f32],
    channels: usize,
    frames: usize,
    delay_samples: usize,
    decay: f64,
    mix: f64,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    if channels == 0 || frames == 0 {
        return;
    }
    if frames <= delay_samples {
        output.copy_from_slice(input);
        return;
    }
    let coeff = (mix * decay) as f32;
    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        out_c[..delay_samples].copy_from_slice(&in_c[..delay_samples]);
        for n in delay_samples..frames {
            out_c[n] = in_c[n] + coeff * in_c[n - delay_samples];
        }
    }
}

/// Planar `[C, T]` feed-forward delay line (`f64`): `y[n] = x[n] + mix * decay * x[n - d]`.
pub fn delay_line_planar_f64(
    input: &[f64],
    output: &mut [f64],
    channels: usize,
    frames: usize,
    delay_samples: usize,
    decay: f64,
    mix: f64,
) {
    assert_eq!(input.len(), channels * frames);
    assert_eq!(output.len(), channels * frames);
    if channels == 0 || frames == 0 {
        return;
    }
    if frames <= delay_samples {
        output.copy_from_slice(input);
        return;
    }
    let coeff = mix * decay;
    for c in 0..channels {
        let in_c = &input[c * frames..(c + 1) * frames];
        let out_c = &mut output[c * frames..(c + 1) * frames];
        out_c[..delay_samples].copy_from_slice(&in_c[..delay_samples]);
        for n in delay_samples..frames {
            out_c[n] = in_c[n] + coeff * in_c[n - delay_samples];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressor_chunk_continuity() {
        let c = 2usize;
        let t = 512usize;
        let x: Vec<f32> = (0..c * t).map(|i| 0.8 * (0.07 * i as f32).sin()).collect();
        let p = CompressorParams {
            threshold_db: -18.0,
            inv_ratio: 0.25,
            knee_db: 6.0,
            makeup_db: 3.0,
            attack_coeff: 0.9,
            release_coeff: 0.99,
            rms_coeff: 0.95,
            is_rms: true,
        };
        let mut full = vec![0.0f32; c * t];
        let mut st_full = vec![0.0f32; c * 3];
        compressor_planar_stateful_f32(&x, &mut full, &mut st_full, c, t, &p);

        let split = 197;
        let mut chunked = vec![0.0f32; c * t];
        let mut st = vec![0.0f32; c * 3];
        let x1: Vec<f32> = (0..c)
            .flat_map(|ch| x[ch * t..ch * t + split].iter().copied())
            .collect();
        let mut y1 = vec![0.0f32; c * split];
        compressor_planar_stateful_f32(&x1, &mut y1, &mut st, c, split, &p);
        let x2: Vec<f32> = (0..c)
            .flat_map(|ch| x[ch * t + split..(ch + 1) * t].iter().copied())
            .collect();
        let mut y2 = vec![0.0f32; c * (t - split)];
        compressor_planar_stateful_f32(&x2, &mut y2, &mut st, c, t - split, &p);
        for ch in 0..c {
            chunked[ch * t..ch * t + split].copy_from_slice(&y1[ch * split..(ch + 1) * split]);
            chunked[ch * t + split..(ch + 1) * t]
                .copy_from_slice(&y2[ch * (t - split)..(ch + 1) * (t - split)]);
        }
        assert_eq!(full, chunked);
        assert_eq!(st_full, st);
    }

    #[test]
    fn reverb_chunk_continuity() {
        let c = 2usize;
        let t = 400usize;
        let x: Vec<f32> = (0..c * t).map(|i| 0.5 * (0.03 * i as f32).sin()).collect();
        let p = ReverbParams {
            fs: 44_100,
            feedback: 0.84,
            damp: 0.2,
            input_gain: 0.015,
            allpass_fb: 0.5,
            wet: 0.3,
            dry: 0.7,
        };
        let dims = compute_reverb_dims(p.fs);
        let mut full = vec![0.0f32; c * t];
        let mut sc1 = vec![0.0f32; c * dims.total];
        let mut fs1 = vec![0.0f32; c * REVERB_NUM_COMBS];
        let mut ix1 = vec![0i32; c * (REVERB_NUM_COMBS + REVERB_NUM_ALLPASS)];
        reverb_planar_stateful_f32(&x, &mut full, &mut sc1, &mut fs1, &mut ix1, c, t, &p);

        let split = 150;
        let mut sc2 = vec![0.0f32; c * dims.total];
        let mut fs2 = vec![0.0f32; c * REVERB_NUM_COMBS];
        let mut ix2 = vec![0i32; c * (REVERB_NUM_COMBS + REVERB_NUM_ALLPASS)];
        let x1: Vec<f32> = (0..c)
            .flat_map(|ch| x[ch * t..ch * t + split].iter().copied())
            .collect();
        let mut y1 = vec![0.0f32; c * split];
        reverb_planar_stateful_f32(&x1, &mut y1, &mut sc2, &mut fs2, &mut ix2, c, split, &p);
        let x2: Vec<f32> = (0..c)
            .flat_map(|ch| x[ch * t + split..(ch + 1) * t].iter().copied())
            .collect();
        let mut y2 = vec![0.0f32; c * (t - split)];
        reverb_planar_stateful_f32(&x2, &mut y2, &mut sc2, &mut fs2, &mut ix2, c, t - split, &p);

        let mut chunked = vec![0.0f32; c * t];
        for ch in 0..c {
            chunked[ch * t..ch * t + split].copy_from_slice(&y1[ch * split..(ch + 1) * split]);
            chunked[ch * t + split..(ch + 1) * t]
                .copy_from_slice(&y2[ch * (t - split)..(ch + 1) * (t - split)]);
        }
        assert_eq!(full, chunked);
        assert_eq!(sc1, sc2);
        assert_eq!(fs1, fs2);
        assert_eq!(ix1, ix2);
    }
}
