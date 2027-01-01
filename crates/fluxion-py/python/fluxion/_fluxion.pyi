"""Type stubs for the compiled `fluxion._fluxion` extension."""

from numpy import float32, float64, int32
from numpy.typing import NDArray

F32 = NDArray[float32]
F64 = NDArray[float64]
I32 = NDArray[int32]

class Chain:
    """A lazy effect chain (a DSP graph). Compose with ``|``/``+``, apply by calling it.

    Constructed by name from the op registry — the generated classes in :mod:`fluxion.filter` and
    :mod:`fluxion.effect` are one ``__new__`` each over this. Parameters you leave out take their
    registry defaults; ``Chain()`` is the pass-through.
    """

    def __new__(cls, name: str | None = ..., *params: float) -> Chain: ...
    def __call__(self, x: F32, fs: int, sides: list[F32] | None = ...) -> F32:
        """Apply the chain at ``fs`` — the same thing as :meth:`process`, so a chain is callable."""
        ...
    def __str__(self) -> str:
        """The canonical chain text, which :func:`chain` reads back."""
        ...
    def process(self, x: F32, fs: int, sides: list[F32] | None = ...) -> F32:
        """Apply the chain at ``fs`` to a 1-D ``(T,)`` or 2-D ``(C, T)`` float32 array (same shape out)."""
        ...
    def taps(
        self, x: F32, fs: int, sides: list[F32] | None = ...
    ) -> tuple[F32, list[dict]]:
        """Apply the chain and return `(audio, readings)` — what its observer taps saw.

        The audio is identical to ``process``'s; a tap reads and never writes. Each reading is a
        dict with ``label`` and ``kind``, plus ``bin_hz``/``magnitude`` for a spectrum or
        ``peak_db``/``rms_db``/``short_term_lufs`` for a meter.
        """
        ...

    def render_region(
        self, x: F32, fs: int, start: int, end: int, automation: Automation | None = ...
    ) -> F32:
        """Render frames ``[start, end)`` — bit-identical to that window of a whole render.

        Costs ``end`` frames of work, not ``end - start``: every op in front of the window
        carries state, so it has to be computed. Raises for a chain containing an op that needs
        the whole signal (``normalize``, ``loudnorm``, ``reverse``, ``limiter``).
        """
        ...

    def automate(self, x: F32, fs: int, automation: Automation) -> F32:
        """Render with automation driving the chain's parameters."""
        ...

    def process_batch(self, x: F32, fs: int) -> F32:
        """Filter a 2-D ``(B, T)`` batch of independent mono signals at ``fs`` → ``(B, T)`` float32.

        Identical to :meth:`process` per row, but routes a pure-filter chain through the batched
        SIMD kernel (rows vectorize across the batch). The CPU batch path; the GPU one is
        ``sos_filter_batch_gpu`` (CUDA wheel only).
        """
        ...
    def sos_coeffs(self, fs: int) -> F32:
        """Flat ``[b0,b1,b2,a1,a2]·n`` designed coefficients for a pure-filter chain at ``fs``."""
        ...
    def save_fxg(self, path: str) -> None:
        """Serialize the whole chain (biquads / FIR taps / gain / delay) to a ``.fxg`` artifact
        that a C/C++ host loads with ``fx_graph_load_fxg`` + ``fx_rt_new``. Sample-rate-agnostic."""
        ...
    def certify(self, fs: int) -> tuple[str, float]:
        """``(verdict, margin)`` on the stability ladder at ``fs`` — the certificate ``fx_rt_new``
        and ``RtChain.from_chain`` gate on."""
        ...
    def __or__(self, other: Chain) -> Chain: ...
    def __add__(self, other: Chain) -> Chain: ...
    def __repr__(self) -> str: ...

class Automation:
    """Curves driving named nodes of a chain. Chainable; each method returns a new instance."""

    def __new__(cls) -> Automation: ...
    def ramp(
        self, node: str, param: str, start: float, end: float, seconds: float
    ) -> Automation: ...
    def db_ramp(
        self, node: str, param: str, start: float, end: float, seconds: float
    ) -> Automation:
        """A fade at a constant rate in decibels — half of a 60 dB fade is -30 dB, not -6."""
        ...

    def lfo(
        self, node: str, param: str, rate_hz: float, low: float, high: float, phase: float
    ) -> Automation: ...
    def points(self, node: str, param: str, points: list[tuple[float, float]]) -> Automation: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

def chain(text: str) -> Chain:
    """Build a chain from the shared text syntax, e.g. ``"highpass(80, 4) | gain(-3dB)"``.

    The same string the CLI's ``--chain``, C's ``fx_chain_from_text`` and the browser accept. A
    syntax or name error raises ``ValueError`` with a caret pointing at the problem.
    """
    ...

def ops_table() -> list[dict]:
    """The op registry: ``name``, ``class``, ``group``, ``variadic``, ``doc``, ``params``.

    What :mod:`fluxion.filter` and :mod:`fluxion.effect` are generated from, and what the
    conformance test compares them against.
    """
    ...

def read_audio(path: str) -> tuple[F32, int]:
    """Read an audio file as ``((channels, frames) float32, fs)``. WAV, FLAC, MP3, OGG."""
    ...

def write_audio(path: str, data: F32, fs: int, bits: int | None = ...) -> None:
    """Write a WAV file. ``bits`` is ``None`` for 32-bit float, or 16 / 24 / 32 for PCM."""
    ...

def ensure_fs(data: F32, from_fs: int, to_fs: int) -> F32:
    """Resample to ``to_fs``, keeping the shape and landing on exactly the expected frame count."""
    ...

class RtChain:
    """A realtime, stateful executor for a :class:`Chain`: streams a signal block-by-block.

    Built once (lower + certify + pre-size), then :meth:`process` filters caller-provided
    float32 blocks in place, allocation-free, carrying filter state across calls and releasing
    the GIL while the Rust kernel runs. One ``RtChain`` is one mono stream — build one per
    channel for multichannel audio.
    """

    @staticmethod
    def from_chain(chain: Chain, fs: int, max_block: int = 4096, channels: int = 1) -> RtChain:
        """Lower ``chain`` at sample rate ``fs`` for blocks up to ``max_block`` samples.

        Certifies stability (an ``unstable`` chain raises ``ValueError``) and rejects chains
        containing an op with no realtime lowering (``normalize`` / ``fade`` / ``reverse`` /
        the modulated effects / feedback).
        """
        ...
    @staticmethod
    def from_sections(sections: F32, max_block: int = 4096, channels: int = 1) -> RtChain:
        """A realtime executor from already-designed ``(n_sections, 5)`` ``[b0,b1,b2,a1,a2]``
        coefficients (e.g. from ``import_state_dict``); ``fs`` is ``None``."""
        ...
    def process(self, input: F32, output: F32) -> None:
        """Filter one block: both 1-D float32 C-contiguous arrays, same length ≤ ``max_block``,
        distinct. State is carried across calls; the call is allocation-free."""
        ...
    def process_planar(self, input: F32, output: F32) -> None:
        """Filter one multichannel block: both 2-D ``(channels, frames)`` float32 C-contiguous."""
        ...
    def set_coeffs(self, node: int, sections: F32, fade_samples: int = 0) -> None:
        """Crossfade the ``node``-th filter (depth-first) to a new ``(n_sections, 5)`` cascade.
        Unstable sections raise ``ValueError``; an out-of-range node raises ``IndexError``.
        Control-plane call (converts + certifies, allocating): call it between blocks from a
        control thread, not from a hard-realtime audio callback."""
        ...
    def reset(self) -> None:
        """Reset all filter state and delay lines to silence (call on seek / source switch)."""
        ...
    @property
    def filter_count(self) -> int: ...
    @property
    def max_block(self) -> int: ...
    @property
    def fs(self) -> int | None: ...
    @property
    def verdict(self) -> str: ...
    @property
    def margin(self) -> float: ...
    def __repr__(self) -> str: ...

def lowpass(cutoff: float, order: int) -> Chain: ...
def highpass(cutoff: float, order: int) -> Chain: ...
def cheby1_lowpass(cutoff: float, order: int, ripple_db: float) -> Chain: ...
def cheby1_highpass(cutoff: float, order: int, ripple_db: float) -> Chain: ...
def cheby2_lowpass(cutoff: float, order: int, atten_db: float) -> Chain: ...
def cheby2_highpass(cutoff: float, order: int, atten_db: float) -> Chain: ...
def reverb(room: float, damping: float, mix: float) -> Chain: ...
def peaking(frequency: float, gain: float, q: float) -> Chain: ...
def low_shelf(cutoff: float, gain: float, q: float) -> Chain: ...
def high_shelf(cutoff: float, gain: float, q: float) -> Chain: ...
def notch(frequency: float, q: float) -> Chain: ...
def bandpass(frequency: float, q: float) -> Chain: ...
def allpass(frequency: float, q: float) -> Chain: ...
def gain(value: float) -> Chain: ...
def normalize(peak: float) -> Chain: ...
def delay(seconds: float, mix: float) -> Chain: ...
def echo(seconds: float, feedback: float, wet: float) -> Chain: ...
def fir(taps: list[float]) -> Chain: ...
def sos_forward(x: F32, coeffs: F32) -> F32: ...
def sos_backward(grad_out: F32, x: F32, coeffs: F32) -> tuple[F32, F32]: ...
def sos_forward_stateful_f32(
    x: F32, sos: F32, state: F32 | None = None
) -> tuple[F32, F32]: ...
def sos_forward_stateful_f64(
    x: F64, sos: F64, state: F64 | None = None
) -> tuple[F64, F64]: ...
def compressor_forward_stateful_f32(
    x: F32,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: F32 | None = None,
) -> tuple[F32, F32]: ...
def compressor_forward_stateful_f64(
    x: F64,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: F64 | None = None,
) -> tuple[F64, F64]: ...
def expander_forward_stateful_f32(
    x: F32,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: F32 | None = None,
) -> tuple[F32, F32]: ...
def expander_forward_stateful_f64(
    x: F64,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: F64 | None = None,
) -> tuple[F64, F64]: ...
def limiter_forward_stateful_f32(
    x: F32,
    peak_env: F32 | None,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    state: F32 | None = None,
    lookahead_samples: int = 0,
) -> tuple[F32, F32]: ...
def limiter_forward_stateful_f64(
    x: F64,
    peak_env: F64 | None,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    state: F64 | None = None,
    lookahead_samples: int = 0,
) -> tuple[F64, F64]: ...
def reverb_forward_stateful_f32(
    x: F32,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
    scratch: F32 | None = None,
    fstore: F32 | None = None,
    idx: I32 | None = None,
) -> tuple[F32, F32, F32, I32]: ...
def reverb_forward_stateful_f64(
    x: F64,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
    scratch: F64 | None = None,
    fstore: F64 | None = None,
    idx: I32 | None = None,
) -> tuple[F64, F64, F64, I32]: ...
def delay_line_forward_f32(x: F32, delay_samples: int, decay: float, mix: float) -> F32: ...
def delay_line_forward_f64(x: F64, delay_samples: int, decay: float, mix: float) -> F64: ...
def cuda_driver_available() -> bool: ...
def reverb_scratch_len(fs: int) -> int: ...
def cuda_sos_sequential_f32(
    x_ptr: int,
    sos_dev_ptr: int,
    state_ptr: int,
    y_ptr: int,
    k_sections: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_sos_sequential_f64(
    x_ptr: int,
    sos_dev_ptr: int,
    state_ptr: int,
    y_ptr: int,
    k_sections: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_sos_cascade_scan_f32(
    x_ptr: int,
    sos_cpu: F64,
    state_ptr: int,
    y_a_ptr: int,
    y_b_ptr: int,
    next_state_ptr: int,
    status_ptr: int,
    aggregate_ptr: int,
    prefix_ptr: int,
    tile_counter_ptr: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_sos_cascade_scan_f64(
    x_ptr: int,
    sos_cpu: F64,
    state_ptr: int,
    y_a_ptr: int,
    y_b_ptr: int,
    next_state_ptr: int,
    status_ptr: int,
    aggregate_ptr: int,
    prefix_ptr: int,
    tile_counter_ptr: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_sos_cascade_oracle_f32(
    x_ptr: int,
    sos_cpu: F64,
    state_ptr: int,
    y_a_ptr: int,
    y_b_ptr: int,
    next_state_ptr: int,
    block_agg_ptr: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_sos_cascade_oracle_f64(
    x_ptr: int,
    sos_cpu: F64,
    state_ptr: int,
    y_a_ptr: int,
    y_b_ptr: int,
    next_state_ptr: int,
    block_agg_ptr: int,
    channels: int,
    frames: int,
    stream: int,
) -> None: ...
def cuda_delay_line_f32(
    input_ptr: int,
    output_ptr: int,
    channels: int,
    frames: int,
    delay_samples: int,
    decay: float,
    mix: float,
    stream: int,
) -> None: ...
def cuda_delay_line_f64(
    input_ptr: int,
    output_ptr: int,
    channels: int,
    frames: int,
    delay_samples: int,
    decay: float,
    mix: float,
    stream: int,
) -> None: ...
def cuda_compressor_f32(
    input_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    stream: int,
) -> None: ...
def cuda_compressor_f64(
    input_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    stream: int,
) -> None: ...
def cuda_expander_f32(
    input_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    stream: int,
) -> None: ...
def cuda_expander_f64(
    input_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    stream: int,
) -> None: ...
def cuda_limiter_f32(
    input_ptr: int,
    peak_env_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    stream: int,
) -> None: ...
def cuda_limiter_f64(
    input_ptr: int,
    peak_env_ptr: int,
    output_ptr: int,
    state_ptr: int,
    channels: int,
    frames: int,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    stream: int,
) -> None: ...
def cuda_reverb_f32(
    input_ptr: int,
    output_ptr: int,
    scratch_ptr: int,
    fstore_ptr: int,
    idx_ptr: int,
    channels: int,
    frames: int,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
    stream: int,
) -> None: ...
def cuda_reverb_f64(
    input_ptr: int,
    output_ptr: int,
    scratch_ptr: int,
    fstore_ptr: int,
    idx_ptr: int,
    channels: int,
    frames: int,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
    stream: int,
) -> None: ...
def certify_sos(sos: F32) -> tuple[str, float]: ...
def load_fxg(path: str) -> Chain: ...
def time_stretch(data: F32, fs: int, ratio: float) -> F32: ...

# Checkpoint import (FLAMO / torchfx DDSP): state-dict of named arrays -> certified
# (n_sections, 5) [b0,b1,b2,a1,a2] rows + stability verdict/margin + embedded fs (if any).
def import_state_dict(
    tensors: dict[str, F32],
    kind: str = "auto",
    fs: int | None = None,
    svf_type: str = "general",
    biquad_type: str = "lowpass",
    eq_f_lo: float = 40.0,
    eq_f_hi: float = 16_000.0,
    eq_max_gain_db: float = 18.0,
    project_stable: bool = False,
) -> tuple[F32, str, float, int | None]: ...

# Chain (n_sections, 5) rows as raw biquad ops, certify at fs, write a standard .fxg graph.
def save_biquad_fxg(
    path: str, sections: F32, fs: int = 48_000, force: bool = False
) -> tuple[str, float]: ...

# True in the CUDA-built ("GPU") wheel, False in the default ("CPU") wheel.
__cuda__: bool

# Defined only in the CUDA-built ("GPU") wheel (guarded by ``if __cuda__`` in ``__init__``); absent
# from the default CPU wheel. Filters a flat ``len(x)/frames``-row batch through an SOS cascade on
# the GPU (bit-accurate vs the CPU path). ``coeffs`` is flat ``[b0,b1,b2,a1,a2]·n_sections``.
def sos_filter_batch_gpu(x: F32, frames: int, coeffs: F32) -> F32: ...
