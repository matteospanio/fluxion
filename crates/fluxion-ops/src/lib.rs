//! `fluxion-ops` — DSP primitives: coefficient design, forward kernels, and analytic backward (VJP).
//!
//! Today this crate provides Butterworth SOS design ([`butterworth_lowpass`] /
//! [`butterworth_highpass`]), the second-order-section cascade filter ([`sos_filter`]), a
//! frequency-response helper ([`sos_magnitude`]), a stability check ([`sos_is_stable`]), simple
//! effects ([`gain`], [`normalize_peak`]), and the **analytic backward passes** that make these ops
//! differentiable: [`biquad_vjp`] / [`sos_vjp`] for IIR filters and [`gain_vjp`] for gain.
//!
//! Owning these backward passes is the project's durable asset: the
//! framework integration crates (`fluxion-autodiff`, `fluxion-py`) *rent* a graph from Burn / torch
//! / jax and register these same forward+backward kernels. FIR/FFT-conv, delay, and reverb ops and
//! their VJPs land in later milestones.
//!
//! Kernels operate on plain `&[f32]` / `&mut [f32]` channels; the graph executor in
//! `fluxion-backend` applies them across a multichannel signal.

pub mod analysis;
pub mod chebyshev;
pub mod delay;
pub mod design;
pub mod dynamics;
pub mod effect;
pub mod fir;
pub mod follower;
pub mod gate;
pub mod iir;
pub mod loudness;
pub mod modulation;
pub mod rbj;
pub mod resample;
pub mod reverb;
pub mod stability;
pub mod stateful;
pub mod stretch;
pub mod transform;
pub mod varispeed;

pub use analysis::measure;
pub use chebyshev::{
    chebyshev1_highpass, chebyshev1_lowpass, chebyshev2_highpass, chebyshev2_lowpass,
};
pub use delay::{delay, delay_frac, delay_vjp, echo, echo_vjp};
pub use design::design_param_grad;
pub use dynamics::{CompandCoeffs, compand, limit};
pub use effect::{
    FadeShape, Overdrive, Tremolo, fade, gain, gain_vjp, normalize_peak, normalize_vjp, overdrive,
    reverse, tremolo,
};
pub use fir::{
    FIR_FFT_THRESHOLD, fft_convolve, fir_filter, fir_filter_auto, fir_vjp, overlap_save,
};
pub use follower::{Detector, Follower, envelope};
pub use gate::{Gate, gate, gate_keyed};
pub use iir::{
    Biquad, Biquad64, BiquadGrad, Sos, biquad_forward, biquad_vjp, butterworth_highpass,
    butterworth_lowpass, sos_filter, sos_filter_in_place, sos_filter_interleaved,
    sos_filter_interleaved_chunk, sos_filter_planar_stateful_f32, sos_filter_planar_stateful_f64,
    sos_input_grad, sos_is_stable, sos_magnitude, sos_vjp,
};
pub use loudness::{
    channel_weights, integrated_loudness, k_weighting, loudness_normalize, loudness_range,
    sample_peak, short_term_loudness, true_peak, true_peak_envelope,
};
pub use modulation::{Chorus, Flanger, Lfo, Phaser, chorus, flanger, phaser};
pub use rbj::{allpass, bandpass, high_shelf, low_shelf, notch, peaking};
pub use resample::{Quality, Resampler};
pub use reverb::{reverb, reverb_with_fs};
pub use stability::{
    Certificate, Verdict, certify_biquad, certify_sos, project_stable, project_stable_flat,
    small_gain_certify,
};
pub use stateful::{
    CompressorParams, ExpanderParams, LimiterParams, REVERB_NUM_ALLPASS, REVERB_NUM_COMBS,
    ReverbDims, ReverbParams, compressor_planar_stateful_f32, compressor_planar_stateful_f64,
    compute_reverb_dims, delay_line_planar_f32, delay_line_planar_f64,
    expander_planar_stateful_f32, expander_planar_stateful_f64, limiter_planar_stateful_f32,
    limiter_planar_stateful_f64, reverb_planar_stateful_f32, reverb_planar_stateful_f64,
};
pub use stretch::{pitch_shift, time_stretch};
pub use varispeed::Varispeed;
