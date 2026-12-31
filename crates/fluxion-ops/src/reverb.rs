//! Schroeder–Moorer reverberation (plan task D8).
//!
//! Four parallel feedback comb filters (with a one-pole low-pass in each feedback loop for
//! frequency-dependent decay — the "damping") are summed and run through two series all-pass
//! filters, then crossfaded with the dry signal. Length-preserving (the tail beyond the input is
//! truncated), matching the engine's contract. Coefficients are the classic Freeverb delays.
//!
//! ponytail: fixed delays (tuned at 44.1 kHz) give a consistent character; scaling them by `fs` and
//! a differentiable VJP (E5) are refinements for later.

/// Reverberate `input` at 44.1 kHz reference tunings: `room_size` in `[0,1]` sets the comb
/// feedback (tail length), `damping` in `[0,1]` rolls off the high end of the tail, `mix` in
/// `[0,1]` is the wet/dry blend.
pub fn reverb(input: &[f32], room_size: f32, damping: f32, mix: f32) -> Vec<f32> {
    reverb_with_fs(input, room_size, damping, mix, 44_100)
}

/// Reverberate `input` with delay lines scaled to sample rate `fs` (reference 44.1 kHz).
///
/// Runs in a single pass using compact circular ring buffers for the 4 parallel damped-feedback
/// combs and 2 series Schroeder all-passes (zero full-signal intermediate allocations).
pub fn reverb_with_fs(input: &[f32], room_size: f32, damping: f32, mix: f32, fs: u32) -> Vec<f32> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    const BASE_COMB_DELAYS: [usize; 4] = [1557, 1617, 1491, 1422];
    const BASE_ALLPASS_DELAYS: [usize; 2] = [225, 556];

    let scale = (fs.max(1) as f64) / 44_100.0;
    let scale_delay = |d: usize| ((d as f64 * scale).round() as usize).max(1);

    let g = room_size.clamp(0.0, 0.98); // < 1 keeps the comb feedback BIBO-stable
    let damp = damping.clamp(0.0, 1.0);
    let one_minus_damp = 1.0 - damp;
    let dry_gain = 1.0 - mix;

    // 4 parallel comb ring buffers + LP filter states.
    let mut comb_bufs: [Vec<f32>; 4] =
        core::array::from_fn(|i| vec![0.0f32; scale_delay(BASE_COMB_DELAYS[i])]);
    let mut comb_idx = [0usize; 4];
    let mut comb_lp = [0.0f32; 4];

    // 2 series Schroeder all-pass ring buffers (x and y delay lines).
    let mut ap_xbufs: [Vec<f32>; 2] =
        core::array::from_fn(|i| vec![0.0f32; scale_delay(BASE_ALLPASS_DELAYS[i])]);
    let mut ap_ybufs: [Vec<f32>; 2] =
        core::array::from_fn(|i| vec![0.0f32; scale_delay(BASE_ALLPASS_DELAYS[i])]);
    let mut ap_idx = [0usize; 2];

    let mut out = Vec::with_capacity(n);
    for &x in input {
        let mut wet = 0.0f32;
        for c in 0..4 {
            let buf = &mut comb_bufs[c];
            let idx = comb_idx[c];
            let yd = buf[idx];
            let lp = yd * one_minus_damp + comb_lp[c] * damp;
            comb_lp[c] = lp;
            let y = x + g * lp;
            buf[idx] = y;
            let next = idx + 1;
            comb_idx[c] = if next == buf.len() { 0 } else { next };
            wet += y;
        }
        wet *= 0.25;

        for a in 0..2 {
            let xb = &mut ap_xbufs[a];
            let yb = &mut ap_ybufs[a];
            let idx = ap_idx[a];
            let xd = xb[idx];
            let yd = yb[idx];
            let y = -0.5 * wet + xd + 0.5 * yd;
            xb[idx] = wet;
            yb[idx] = y;
            let next = idx + 1;
            ap_idx[a] = if next == xb.len() { 0 } else { next };
            wet = y;
        }

        out.push(dry_gain * x + mix * wet);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::reverb;

    #[test]
    fn length_preserving_and_finite() {
        let x: Vec<f32> = (0..4000).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let y = reverb(&x, 0.8, 0.3, 0.5);
        assert_eq!(y.len(), x.len());
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dry_when_mix_zero_and_decays() {
        let x: Vec<f32> = (0..4000).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        // mix=0 → dry passthrough.
        let dry = reverb(&x, 0.8, 0.2, 0.0);
        assert!((dry[0] - 1.0).abs() < 1e-6);
        assert!(dry[1..].iter().all(|&v| v.abs() < 1e-6));
        // wet impulse response has energy spread into the tail (after the first comb delay).
        let wet = reverb(&x, 0.85, 0.2, 1.0);
        let tail: f32 = wet[1557..2200].iter().map(|v| v.abs()).sum();
        assert!(tail > 1e-3, "reverb tail is silent");
    }

    #[test]
    fn stable_at_max_room_size() {
        // room_size is clamped < 1, so even a long input stays bounded.
        let x: Vec<f32> = (0..20_000).map(|i| (0.05 * i as f32).sin()).collect();
        let y = reverb(&x, 1.0, 0.0, 1.0);
        assert!(y.iter().all(|v| v.abs() < 50.0), "reverb blew up");
    }
}
