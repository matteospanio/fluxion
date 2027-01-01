//! Dynamic CUDA Driver API loader (`libcuda.so.1` / `nvcuda.dll`) and per-context kernel cache.
//!
//! Zero link-time dependency on `libcuda`, `libcudart`, or `libtorch`. On CPU-only hosts where the
//! NVIDIA driver library is absent, [`is_driver_available`] returns `false` cleanly.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::ptr;
use std::sync::{Mutex, OnceLock};

/// Embedded forward-compatible PTX (`compute_75`) with trailing NUL terminator for
/// `cuModuleLoadData`.
pub(crate) const DSP_KERNELS_PTX: &str = concat!(include_str!("../kernels/dsp_kernels.ptx"), "\0");

/// All 24 exported kernel symbol names in [`DSP_KERNELS_PTX`].
#[cfg(test)]
pub(crate) const KERNEL_NAMES: [&str; 24] = [
    "fused_sos_sequential_f32",
    "fused_sos_sequential_f64",
    "fused_scan_df2t_f32",
    "fused_scan_df2t_f64",
    "oracle_phase1_df2t_f32",
    "oracle_phase1_df2t_f64",
    "oracle_phase2_df2t_f32",
    "oracle_phase2_df2t_f64",
    "oracle_phase3_df2t_f32",
    "oracle_phase3_df2t_f64",
    "delay_line_f32",
    "delay_line_f64",
    "compressor_peak_f32",
    "compressor_rms_f32",
    "compressor_peak_f64",
    "compressor_rms_f64",
    "expander_peak_f32",
    "expander_rms_f32",
    "expander_peak_f64",
    "expander_rms_f64",
    "limiter_f32",
    "limiter_f64",
    "reverb_f32",
    "reverb_f64",
];

type CuResult = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
pub(crate) type CuFunction = *mut c_void;
type CuStream = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;

/// Error returned by CUDA Driver API loading, module compilation, or kernel launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// NVIDIA CUDA driver library (`libcuda.so.1` / `nvcuda.dll`) is unavailable or missing a symbol.
    DriverUnavailable(String),
    /// No active CUDA context on the calling thread (`cuCtxGetCurrent` returned NULL).
    NoActiveContext,
    /// Invalid host-side argument (e.g., null device pointer, zero `a0`, out-of-range grid dim).
    InvalidArgument(String),
    /// A CUDA Driver API call returned a non-zero `CUresult`.
    DriverCall {
        /// Driver API function name.
        call: &'static str,
        /// Numeric `CUresult` status code.
        code: i32,
        /// Human-readable error description from `cuGetErrorString` (when available).
        message: String,
    },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverUnavailable(msg) => write!(f, "CUDA driver unavailable: {msg}"),
            Self::NoActiveContext => write!(
                f,
                "no active CUDA context on current thread (activate a CUDA device before launching)"
            ),
            Self::InvalidArgument(msg) => write!(f, "invalid CUDA kernel argument: {msg}"),
            Self::DriverCall {
                call,
                code,
                message,
            } => write!(f, "{call} failed (CUresult={code}): {message}"),
        }
    }
}

impl std::error::Error for CudaError {}

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "system" fn(*mut CuContext) -> CuResult;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuGetErrorString = unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult;

/// Loaded `CUfunction` handles for one `CUcontext`.
///
/// `Copy` so the hot path copies 24 pointers out of the mutex with zero heap allocation or refcount
/// traffic — keeping every post-warmup launch 100% CUDA Graph capture-safe.
#[derive(Clone, Copy)]
pub(crate) struct LoadedKernels {
    _module: CuModule,
    pub(crate) fused_sos_sequential_f32: CuFunction,
    pub(crate) fused_sos_sequential_f64: CuFunction,
    pub(crate) fused_scan_df2t_f32: CuFunction,
    pub(crate) fused_scan_df2t_f64: CuFunction,
    pub(crate) oracle_phase1_df2t_f32: CuFunction,
    pub(crate) oracle_phase1_df2t_f64: CuFunction,
    pub(crate) oracle_phase2_df2t_f32: CuFunction,
    pub(crate) oracle_phase2_df2t_f64: CuFunction,
    pub(crate) oracle_phase3_df2t_f32: CuFunction,
    pub(crate) oracle_phase3_df2t_f64: CuFunction,
    pub(crate) delay_line_f32: CuFunction,
    pub(crate) delay_line_f64: CuFunction,
    pub(crate) compressor_peak_f32: CuFunction,
    pub(crate) compressor_rms_f32: CuFunction,
    pub(crate) compressor_peak_f64: CuFunction,
    pub(crate) compressor_rms_f64: CuFunction,
    pub(crate) expander_peak_f32: CuFunction,
    pub(crate) expander_rms_f32: CuFunction,
    pub(crate) expander_peak_f64: CuFunction,
    pub(crate) expander_rms_f64: CuFunction,
    pub(crate) limiter_f32: CuFunction,
    pub(crate) limiter_f64: CuFunction,
    pub(crate) reverb_f32: CuFunction,
    pub(crate) reverb_f64: CuFunction,
}

// SAFETY: CUDA `CUmodule` and `CUfunction` handles are thread-safe opaque driver handles valid
// across threads bound to the same CUDA context.
unsafe impl Send for LoadedKernels {}
unsafe impl Sync for LoadedKernels {}

pub(crate) struct DriverApi {
    cu_init: FnCuInit,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_ctx_get_current: FnCuCtxGetCurrent,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_get_error_string: FnCuGetErrorString,
    modules: Mutex<HashMap<usize, LoadedKernels>>,
}

// SAFETY: CUDA Driver API function pointers are process-global; `modules` is synchronized by Mutex.
unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER: OnceLock<Result<DriverApi, CudaError>> = OnceLock::new();

#[cfg(unix)]
mod dynlib {
    use super::CudaError;
    use std::ffi::{CStr, c_void};

    pub(super) struct LibHandle(*mut c_void);

    pub(super) fn open_cuda_driver() -> Result<LibHandle, CudaError> {
        let name = c"libcuda.so.1";
        // SAFETY: `name` is a static NUL-terminated C string; handle is kept open for process lifetime.
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(CudaError::DriverUnavailable(
                "could not load libcuda.so.1".to_string(),
            ));
        }
        Ok(LibHandle(handle))
    }

    pub(super) fn get_symbol(lib: &LibHandle, sym: &CStr) -> Result<*const c_void, CudaError> {
        // SAFETY: `lib.0` is a valid dlopen handle and `sym` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(lib.0, sym.as_ptr()) };
        if ptr.is_null() {
            return Err(CudaError::DriverUnavailable(format!(
                "missing CUDA Driver symbol {:?}",
                sym
            )));
        }
        Ok(ptr.cast_const())
    }
}

#[cfg(windows)]
mod dynlib {
    use super::CudaError;
    use std::ffi::{CStr, c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    }

    pub(super) struct LibHandle(*mut c_void);

    pub(super) fn open_cuda_driver() -> Result<LibHandle, CudaError> {
        let name = c"nvcuda.dll";
        // SAFETY: `name` is a static NUL-terminated C string; handle is kept open for process lifetime.
        let handle = unsafe { LoadLibraryA(name.as_ptr()) };
        if handle.is_null() {
            return Err(CudaError::DriverUnavailable(
                "could not load nvcuda.dll".to_string(),
            ));
        }
        Ok(LibHandle(handle))
    }

    pub(super) fn get_symbol(lib: &LibHandle, sym: &CStr) -> Result<*const c_void, CudaError> {
        // SAFETY: `lib.0` is a valid HMODULE and `sym` is NUL-terminated.
        let ptr = unsafe { GetProcAddress(lib.0, sym.as_ptr()) };
        if ptr.is_null() {
            return Err(CudaError::DriverUnavailable(format!(
                "missing CUDA Driver symbol {:?}",
                sym
            )));
        }
        Ok(ptr)
    }
}

#[cfg(not(any(unix, windows)))]
mod dynlib {
    use super::CudaError;
    use std::ffi::{CStr, c_void};

    pub(super) struct LibHandle;

    pub(super) fn open_cuda_driver() -> Result<LibHandle, CudaError> {
        Err(CudaError::DriverUnavailable(
            "CUDA Driver API is not supported on this platform".to_string(),
        ))
    }

    pub(super) fn get_symbol(_lib: &LibHandle, _sym: &CStr) -> Result<*const c_void, CudaError> {
        Err(CudaError::DriverUnavailable(
            "CUDA Driver API is not supported on this platform".to_string(),
        ))
    }
}

fn load_driver_api() -> Result<DriverApi, CudaError> {
    let lib = dynlib::open_cuda_driver()?;
    macro_rules! sym {
        ($name:literal, $ty:ty) => {{
            let raw = dynlib::get_symbol(&lib, $name)?;
            // SAFETY: `raw` is a non-null symbol pointer resolved from the CUDA Driver library
            // matching the documented CUDA Driver API signature `$ty`.
            unsafe { std::mem::transmute::<*const c_void, $ty>(raw) }
        }};
    }
    Ok(DriverApi {
        cu_init: sym!(c"cuInit", FnCuInit),
        cu_device_get_count: sym!(c"cuDeviceGetCount", FnCuDeviceGetCount),
        cu_ctx_get_current: sym!(c"cuCtxGetCurrent", FnCuCtxGetCurrent),
        cu_module_load_data: sym!(c"cuModuleLoadData", FnCuModuleLoadData),
        cu_module_get_function: sym!(c"cuModuleGetFunction", FnCuModuleGetFunction),
        cu_launch_kernel: sym!(c"cuLaunchKernel", FnCuLaunchKernel),
        cu_get_error_string: sym!(c"cuGetErrorString", FnCuGetErrorString),
        modules: Mutex::new(HashMap::new()),
    })
}

pub(crate) fn driver() -> Result<&'static DriverApi, CudaError> {
    DRIVER
        .get_or_init(load_driver_api)
        .as_ref()
        .map_err(Clone::clone)
}

/// Returns `true` iff the NVIDIA CUDA Driver library is loadable, `cuInit(0)` succeeds, and at
/// least one CUDA device is present.
pub(crate) fn is_driver_available() -> bool {
    let Ok(api) = driver() else {
        return false;
    };
    // SAFETY: `cuInit(0)` is idempotent and thread-safe; `cuDeviceGetCount` writes one `c_int`.
    unsafe {
        if (api.cu_init)(0) != CUDA_SUCCESS {
            return false;
        }
        let mut count: c_int = 0;
        if (api.cu_device_get_count)(&mut count) != CUDA_SUCCESS {
            return false;
        }
        count > 0
    }
}

impl DriverApi {
    fn check(&self, call: &'static str, code: CuResult) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut msg_ptr: *const c_char = ptr::null();
        // SAFETY: `cuGetErrorString` writes a static string pointer into `msg_ptr`.
        let message = unsafe {
            if (self.cu_get_error_string)(code, &mut msg_ptr) == CUDA_SUCCESS && !msg_ptr.is_null()
            {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            } else {
                format!("unknown CUDA error {code}")
            }
        };
        Err(CudaError::DriverCall {
            call,
            code,
            message,
        })
    }

    fn load_fn(&self, module: CuModule, name: &CStr) -> Result<CuFunction, CudaError> {
        let mut func: CuFunction = ptr::null_mut();
        // SAFETY: `module` is a valid loaded `CUmodule` and `name` is NUL-terminated.
        let rc = unsafe { (self.cu_module_get_function)(&mut func, module, name.as_ptr()) };
        self.check("cuModuleGetFunction", rc)?;
        Ok(func)
    }

    /// Return the cached [`LoadedKernels`] for the active `CUcontext`, loading the embedded PTX
    /// module on the first call for this context.
    pub(crate) fn kernels_for_current_ctx(&self) -> Result<LoadedKernels, CudaError> {
        let mut ctx: CuContext = ptr::null_mut();
        // SAFETY: `cuCtxGetCurrent` writes the active thread context pointer (or NULL).
        let rc = unsafe { (self.cu_ctx_get_current)(&mut ctx) };
        self.check("cuCtxGetCurrent", rc)?;
        if ctx.is_null() {
            return Err(CudaError::NoActiveContext);
        }
        let key = ctx as usize;

        // Fast path: already loaded (zero driver calls, CUDA Graph capture-safe).
        {
            let guard = self.modules.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&kernels) = guard.get(&key) {
                return Ok(kernels);
            }
        }

        // Cold path: JIT-load embedded PTX into the active context and resolve all 24 functions.
        let mut module: CuModule = ptr::null_mut();
        // SAFETY: `DSP_KERNELS_PTX` is a static NUL-terminated PTX string.
        let rc = unsafe {
            (self.cu_module_load_data)(&mut module, DSP_KERNELS_PTX.as_ptr().cast::<c_void>())
        };
        self.check("cuModuleLoadData", rc)?;

        let kernels = LoadedKernels {
            _module: module,
            fused_sos_sequential_f32: self.load_fn(module, c"fused_sos_sequential_f32")?,
            fused_sos_sequential_f64: self.load_fn(module, c"fused_sos_sequential_f64")?,
            fused_scan_df2t_f32: self.load_fn(module, c"fused_scan_df2t_f32")?,
            fused_scan_df2t_f64: self.load_fn(module, c"fused_scan_df2t_f64")?,
            oracle_phase1_df2t_f32: self.load_fn(module, c"oracle_phase1_df2t_f32")?,
            oracle_phase1_df2t_f64: self.load_fn(module, c"oracle_phase1_df2t_f64")?,
            oracle_phase2_df2t_f32: self.load_fn(module, c"oracle_phase2_df2t_f32")?,
            oracle_phase2_df2t_f64: self.load_fn(module, c"oracle_phase2_df2t_f64")?,
            oracle_phase3_df2t_f32: self.load_fn(module, c"oracle_phase3_df2t_f32")?,
            oracle_phase3_df2t_f64: self.load_fn(module, c"oracle_phase3_df2t_f64")?,
            delay_line_f32: self.load_fn(module, c"delay_line_f32")?,
            delay_line_f64: self.load_fn(module, c"delay_line_f64")?,
            compressor_peak_f32: self.load_fn(module, c"compressor_peak_f32")?,
            compressor_rms_f32: self.load_fn(module, c"compressor_rms_f32")?,
            compressor_peak_f64: self.load_fn(module, c"compressor_peak_f64")?,
            compressor_rms_f64: self.load_fn(module, c"compressor_rms_f64")?,
            expander_peak_f32: self.load_fn(module, c"expander_peak_f32")?,
            expander_rms_f32: self.load_fn(module, c"expander_rms_f32")?,
            expander_peak_f64: self.load_fn(module, c"expander_peak_f64")?,
            expander_rms_f64: self.load_fn(module, c"expander_rms_f64")?,
            limiter_f32: self.load_fn(module, c"limiter_f32")?,
            limiter_f64: self.load_fn(module, c"limiter_f64")?,
            reverb_f32: self.load_fn(module, c"reverb_f32")?,
            reverb_f64: self.load_fn(module, c"reverb_f64")?,
        };

        let mut guard = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        Ok(*guard.entry(key).or_insert(kernels))
    }

    /// Launch `func` on `stream` with `params`.
    ///
    /// # Safety
    /// Caller must ensure every pointer in `params` points to a host value matching the kernel's
    /// PTX `.param` types and that all referenced device pointers remain valid until the stream
    /// completes.
    pub(crate) unsafe fn launch(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: u64,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream as CuStream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.check("cuLaunchKernel", rc)
    }
}
