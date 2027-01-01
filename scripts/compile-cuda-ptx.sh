#!/usr/bin/env bash
# Compile crates/fluxion-cuda/kernels/dsp_kernels.cu into forward-compatible PTX
# (`compute_75`, Turing+ -> Ampere/Ada/Hopper/Blackwell) embedded by fluxion-dsp-cuda.
#
# Usage:
#   ./scripts/compile-cuda-ptx.sh
#   NVCC=/usr/local/cuda-12.4/bin/nvcc ./scripts/compile-cuda-ptx.sh
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
nvcc_bin=${NVCC:-nvcc}
src="$root/crates/fluxion-cuda/kernels/dsp_kernels.cu"
dst="$root/crates/fluxion-cuda/kernels/dsp_kernels.ptx"

"$nvcc_bin" --ptx -arch=compute_75 -std=c++17 -O3 -o "$dst" "$src"

expected=(
  fused_sos_sequential_f32
  fused_sos_sequential_f64
  fused_scan_df2t_f32
  fused_scan_df2t_f64
  oracle_phase1_df2t_f32
  oracle_phase1_df2t_f64
  oracle_phase2_df2t_f32
  oracle_phase2_df2t_f64
  oracle_phase3_df2t_f32
  oracle_phase3_df2t_f64
  delay_line_f32
  delay_line_f64
  compressor_peak_f32
  compressor_rms_f32
  compressor_peak_f64
  compressor_rms_f64
  expander_peak_f32
  expander_rms_f32
  expander_peak_f64
  expander_rms_f64
  limiter_f32
  limiter_f64
  reverb_f32
  reverb_f64
)

for sym in "${expected[@]}"; do
  if ! grep -q "\.visible \.entry ${sym}(" "$dst"; then
    echo "ERROR: missing PTX entry point: $sym" >&2
    exit 1
  fi
done

echo "Compiled ${#expected[@]} PTX kernels -> $dst ($(wc -c < "$dst") bytes)"
