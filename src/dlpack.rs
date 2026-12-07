//! Exchange audio with other tensor libraries through [DLPack].
//!
//! DLPack is a small C interface for handing an n-dimensional array from one
//! library to another without copying it. The receiving library reads the
//! sender's memory directly and calls the sender's deleter when it is done.
//!
//! - [`AudioDlpack::into_dlpack`] turns audio into a [`DlpackTensor`]. Mono
//!   audio becomes a 1-D tensor of shape `[samples]` and multi-channel audio a
//!   2-D tensor of shape `[channels, samples]`. Owned audio is moved, not
//!   copied, whatever its strides.
//! - [`DlpackTensor::as_audio`] views a tensor as [`AudioSamples`] without
//!   copying, and [`DlpackTensor::into_audio`] makes owned audio from it.
//! - [`DlpackTensor::into_raw_versioned`] and [`DlpackTensor::into_raw_legacy`]
//!   hand the C struct to other code; [`DlpackTensor::from_raw_versioned`] and
//!   [`DlpackTensor::from_raw_legacy`] take one back.
//!
//! The sample type never changes. A tensor whose data type differs from the
//! requested sample type is an error, not a conversion. `u8`, `i16`, `i32`,
//! `f32` and `f64` map to the DLPack types of the same width. [`I24`](crate::I24)
//! has no DLPack type, so convert it to `i32` or `f32` first. A tensor carries
//! no sample rate: give it again when importing.
//!
//! ```rust
//! use audio_samples::dlpack::AudioDlpack;
//! use audio_samples::{AudioSamples, sample_rate};
//! use ndarray::array;
//!
//! let audio = AudioSamples::new_multi_channel(
//!     array![[0.1f32, 0.2, 0.3], [-0.1, -0.2, -0.3]],
//!     sample_rate!(16000),
//! )?;
//! let data_ptr = audio.as_slice().ok_or("the samples are not contiguous")?.as_ptr();
//!
//! let tensor = audio.into_dlpack()?;
//! assert_eq!(tensor.shape(), &[2, 3]);
//!
//! // Read it in place.
//! let view = tensor.as_audio::<f32>(sample_rate!(16000))?;
//! assert_eq!(view.samples_per_channel().get(), 3);
//!
//! // Asking for another sample type is an error.
//! assert!(tensor.as_audio::<i16>(sample_rate!(16000)).is_err());
//!
//! // Taking back a tensor this crate made does not copy.
//! let back = tensor.into_audio::<f32>(sample_rate!(16000))?;
//! assert_eq!(back.as_slice().ok_or("the samples are not contiguous")?.as_ptr(), data_ptr);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Using it with candle, ort and tch
//!
//! None of these three crates reads DLPack from Rust, so this module adds no
//! helpers for them and does not depend on them. Each takes the data directly:
//!
//! - **ort**: `TensorRef::from_array_view((shape, slice))` borrows a contiguous
//!   slice without copying. Use [`AudioSamples::as_slice`] and the shape
//!   `[channels, samples]` (or `[1, samples]` for a batch of one).
//! - **candle**: `Tensor::from_slice(slice, shape, &Device::Cpu)` copies the
//!   slice into a candle tensor.
//! - **tch**: `Tensor::from_slice` copies. The unsafe `Tensor::from_blob`
//!   borrows memory without copying; pass it [`DlpackTensor::data_ptr`],
//!   [`DlpackTensor::shape`] and the strides, and keep the `DlpackTensor` alive
//!   for as long as the tch tensor.
//!
//! DLPack itself is for code outside Rust: libtorch's C++ `at::fromDLPack`,
//! and Python libraries (PyTorch, JAX, NumPy, CuPy) through a `PyCapsule` that
//! wraps the pointer from [`DlpackTensor::into_raw_versioned`] (capsule name
//! `"dltensor_versioned"`) or [`DlpackTensor::into_raw_legacy`] (`"dltensor"`).
//!
//! [DLPack]: https://dmlc.github.io/dlpack/latest/

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::repr::SampleRate;
use ndarray::{ArrayD, ArrayView1, ArrayView2, Ix1, Ix2, ShapeBuilder};

use crate::{
    AudioData, AudioSampleError, AudioSampleResult, AudioSamples, LayoutError, ParameterError,
    SampleType, StandardSample,
};

/// The DLPack C structs and constants, version 1.1.
///
/// They match `dlpack.h` field for field. Most code needs only
/// [`DlpackTensor`]; these are for passing the raw pointers to C or Python.
pub mod ffi {
    use std::ffi::c_void;

    /// Major DLPack version this module produces and accepts.
    pub const DLPACK_MAJOR_VERSION: u32 = 1;
    /// Minor DLPack version this module produces.
    pub const DLPACK_MINOR_VERSION: u32 = 1;

    /// Flag bit: the consumer must not write to the data.
    pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1;
    /// Flag bit: the producer copied the data to make this tensor.
    pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

    /// Device type of ordinary CPU memory.
    pub const K_DL_CPU: i32 = 1;
    /// Device type of CUDA GPU memory.
    pub const K_DL_CUDA: i32 = 2;

    /// Data type code of signed integers.
    pub const K_DL_INT: u8 = 0;
    /// Data type code of unsigned integers.
    pub const K_DL_UINT: u8 = 1;
    /// Data type code of IEEE floating-point numbers.
    pub const K_DL_FLOAT: u8 = 2;

    /// A DLPack version number.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct DLPackVersion {
        /// Major version. Different major versions are not compatible.
        pub major: u32,
        /// Minor version.
        pub minor: u32,
    }

    /// Where the data lives.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct DLDevice {
        /// Device type, such as [`K_DL_CPU`].
        pub device_type: i32,
        /// Device index, 0 for the CPU.
        pub device_id: i32,
    }

    /// The type of each element.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct DLDataType {
        /// Type code, such as [`K_DL_FLOAT`].
        pub code: u8,
        /// Bits per element.
        pub bits: u8,
        /// Vector lanes per element; 1 for plain numbers.
        pub lanes: u16,
    }

    /// A borrowed description of an n-dimensional array.
    #[repr(C)]
    #[derive(Debug)]
    pub struct DLTensor {
        /// Start of the allocation. Add `byte_offset` to reach the first element.
        pub data: *mut c_void,
        /// Where `data` lives.
        pub device: DLDevice,
        /// Number of dimensions.
        pub ndim: i32,
        /// Element type.
        pub dtype: DLDataType,
        /// `ndim` dimension lengths.
        pub shape: *mut i64,
        /// `ndim` strides counted in elements, or null for a compact row-major array.
        pub strides: *mut i64,
        /// Bytes from `data` to the first element.
        pub byte_offset: u64,
    }

    /// A tensor with its owner, from DLPack before version 1.0.
    #[repr(C)]
    #[derive(Debug)]
    pub struct DLManagedTensor {
        /// The array.
        pub dl_tensor: DLTensor,
        /// Owner state for the deleter.
        pub manager_ctx: *mut c_void,
        /// Frees the tensor. The consumer calls it once when done.
        pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
    }

    /// A tensor with its owner, version and flags, from DLPack 1.0 on.
    #[repr(C)]
    #[derive(Debug)]
    pub struct DLManagedTensorVersioned {
        /// The DLPack version of this struct.
        pub version: DLPackVersion,
        /// Owner state for the deleter.
        pub manager_ctx: *mut c_void,
        /// Frees the tensor. The consumer calls it once when done.
        pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
        /// Bit flags such as [`DLPACK_FLAG_BITMASK_READ_ONLY`].
        pub flags: u64,
        /// The array.
        pub dl_tensor: DLTensor,
    }
}

use ffi::{
    DLDataType, DLDevice, DLManagedTensor, DLManagedTensorVersioned, DLPackVersion, DLTensor,
};

/// The DLPack data type of a sample type, or `None` for [`I24`](crate::I24).
const fn dtype_of(sample_type: SampleType) -> Option<DLDataType> {
    let (code, bits) = match sample_type {
        SampleType::U8 => (ffi::K_DL_UINT, 8),
        SampleType::I16 => (ffi::K_DL_INT, 16),
        SampleType::I32 => (ffi::K_DL_INT, 32),
        SampleType::F32 => (ffi::K_DL_FLOAT, 32),
        SampleType::F64 => (ffi::K_DL_FLOAT, 64),
        SampleType::I24 => return None,
    };
    Some(DLDataType {
        code,
        bits,
        lanes: 1,
    })
}

/// A readable name for a DLPack data type, such as `float32`.
fn dtype_name(dtype: DLDataType) -> String {
    let kind = match dtype.code {
        ffi::K_DL_INT => "int",
        ffi::K_DL_UINT => "uint",
        ffi::K_DL_FLOAT => "float",
        3 => "opaque",
        4 => "bfloat",
        5 => "complex",
        6 => "bool",
        _ => "unknown",
    };
    if dtype.lanes == 1 {
        format!("{kind}{}", dtype.bits)
    } else {
        format!("{kind}{}x{}", dtype.bits, dtype.lanes)
    }
}

fn i24_error(operation: &str) -> AudioSampleError {
    AudioSampleError::unsupported(
        operation,
        "DLPack has no 24-bit integer type; convert the audio to i32 or f32 first",
    )
}

fn to_i64(value: usize, what: &str) -> AudioSampleResult<i64> {
    i64::try_from(value).map_err(|_| {
        AudioSampleError::unsupported(
            "into_dlpack",
            format!("the {what} {value} does not fit in a DLPack int64"),
        )
    })
}

/// Marks tensors made by [`AudioDlpack::into_dlpack`]. Its address is stored as
/// `manager_ctx`, so [`DlpackTensor::into_audio`] can recognise them.
static EXPORT_TAG: u8 = 0;

/// What [`AudioDlpack::into_dlpack`] allocates. `managed` comes first so a
/// pointer to it is also a pointer to the whole struct.
#[repr(C)]
struct Exported<T> {
    managed: DLManagedTensorVersioned,
    array: ArrayD<T>,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn delete_exported<T>(ptr: *mut DLManagedTensorVersioned) {
    if !ptr.is_null() {
        // SAFETY: `ptr` came from `Box::into_raw` on an `Exported<T>` in `into_dlpack`,
        // and DLPack calls the deleter once.
        drop(unsafe { Box::from_raw(ptr.cast::<Exported<T>>()) });
    }
}

/// A versioned tensor that owns a legacy one, made by
/// [`DlpackTensor::from_raw_legacy`].
#[repr(C)]
struct WrappedLegacy {
    managed: DLManagedTensorVersioned,
    inner: *mut DLManagedTensor,
}

unsafe extern "C" fn delete_wrapped_legacy(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` came from `Box::into_raw` on a `WrappedLegacy`, and DLPack
    // calls the deleter once.
    let wrapper = unsafe { Box::from_raw(ptr.cast::<WrappedLegacy>()) };
    // SAFETY: `inner` was a valid legacy tensor handed over in `from_raw_legacy`.
    if let Some(deleter) = unsafe { (*wrapper.inner).deleter } {
        // SAFETY: the inner tensor is deleted once, here.
        unsafe { deleter(wrapper.inner) };
    }
}

/// A legacy tensor that owns a versioned one, made by
/// [`DlpackTensor::into_raw_legacy`].
#[repr(C)]
struct WrappedVersioned {
    managed: DLManagedTensor,
    inner: *mut DLManagedTensorVersioned,
}

unsafe extern "C" fn delete_wrapped_versioned(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` came from `Box::into_raw` on a `WrappedVersioned`, and
    // DLPack calls the deleter once.
    let wrapper = unsafe { Box::from_raw(ptr.cast::<WrappedVersioned>()) };
    // SAFETY: `inner` was a valid versioned tensor owned by a `DlpackTensor`.
    if let Some(deleter) = unsafe { (*wrapper.inner).deleter } {
        // SAFETY: the inner tensor is deleted once, here.
        unsafe { deleter(wrapper.inner) };
    }
}

/// An owned DLPack tensor.
///
/// Dropping it calls the producer's deleter once. Make one with
/// [`AudioDlpack::into_dlpack`] or take one from other code with
/// [`from_raw_versioned`](Self::from_raw_versioned) or
/// [`from_raw_legacy`](Self::from_raw_legacy).
///
/// It is not `Send`: a tensor from other code may need to be freed on the
/// thread that made it.
#[derive(Debug)]
pub struct DlpackTensor {
    ptr: NonNull<DLManagedTensorVersioned>,
}

impl Drop for DlpackTensor {
    fn drop(&mut self) {
        // SAFETY: `ptr` is a valid tensor that this value owns.
        if let Some(deleter) = unsafe { self.ptr.as_ref().deleter } {
            // SAFETY: ownership ends here, so the deleter runs once.
            unsafe { deleter(self.ptr.as_ptr()) };
        }
    }
}

impl DlpackTensor {
    /// Takes ownership of a DLPack 1.x tensor from other code.
    ///
    /// # Errors
    /// - [`ParameterError`] if `ptr` is null.
    /// - [`AudioSampleError::Unsupported`] if the major version is not 1. The
    ///   tensor's deleter is called first, because ownership has passed here.
    ///
    /// # Safety
    /// `ptr` must be null or point to a valid `DLManagedTensorVersioned` that
    /// nothing else will use or delete. Its data, shape and strides must stay
    /// valid until its deleter runs.
    pub unsafe fn from_raw_versioned(
        ptr: *mut DLManagedTensorVersioned,
    ) -> AudioSampleResult<Self> {
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            ParameterError::invalid_value("ptr", "the DLPack tensor pointer is null")
        })?;
        let tensor = Self { ptr };
        let version = tensor.version();
        if version.major != ffi::DLPACK_MAJOR_VERSION {
            drop(tensor);
            return Err(AudioSampleError::unsupported(
                "from_raw_versioned",
                format!(
                    "the tensor uses DLPack {}.{}; only major version {} is supported",
                    version.major,
                    version.minor,
                    ffi::DLPACK_MAJOR_VERSION
                ),
            ));
        }
        Ok(tensor)
    }

    /// Takes ownership of a tensor in the format before DLPack 1.0.
    ///
    /// The tensor counts as writable, since the old format has no flags.
    ///
    /// # Errors
    /// [`ParameterError`] if `ptr` is null.
    ///
    /// # Safety
    /// `ptr` must be null or point to a valid `DLManagedTensor` that nothing
    /// else will use or delete. Its data, shape and strides must stay valid
    /// until its deleter runs.
    pub unsafe fn from_raw_legacy(ptr: *mut DLManagedTensor) -> AudioSampleResult<Self> {
        if ptr.is_null() {
            return Err(
                ParameterError::invalid_value("ptr", "the DLPack tensor pointer is null").into(),
            );
        }
        // SAFETY: the caller guarantees `ptr` is a valid tensor. The copy keeps
        // pointing at the inner tensor's shape and strides, which stay alive
        // until the wrapper's deleter frees the inner tensor.
        let dl = unsafe { std::ptr::read(&raw const (*ptr).dl_tensor) };
        let wrapper = Box::new(WrappedLegacy {
            managed: DLManagedTensorVersioned {
                version: DLPackVersion {
                    major: ffi::DLPACK_MAJOR_VERSION,
                    minor: ffi::DLPACK_MINOR_VERSION,
                },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(delete_wrapped_legacy),
                flags: 0,
                dl_tensor: dl,
            },
            inner: ptr,
        });
        let raw = Box::into_raw(wrapper).cast::<DLManagedTensorVersioned>();
        // SAFETY: `raw` comes from `Box::into_raw`, so it is not null.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        Ok(Self { ptr })
    }

    /// Gives up ownership and returns the DLPack 1.x struct.
    ///
    /// Whoever receives the pointer must call its deleter once.
    #[must_use]
    pub fn into_raw_versioned(self) -> *mut DLManagedTensorVersioned {
        let ptr = self.ptr.as_ptr();
        std::mem::forget(self);
        ptr
    }

    /// Gives up ownership and returns a struct in the format before DLPack 1.0,
    /// for consumers that do not read 1.x.
    ///
    /// Whoever receives the pointer must call its deleter once.
    ///
    /// # Errors
    /// [`AudioSampleError::Unsupported`] if the tensor is read-only, because the
    /// old format cannot say so. The tensor is dropped. Check
    /// [`is_read_only`](Self::is_read_only) first to keep it.
    pub fn into_raw_legacy(self) -> AudioSampleResult<*mut DLManagedTensor> {
        if self.is_read_only() {
            return Err(AudioSampleError::unsupported(
                "into_raw_legacy",
                "the tensor is read-only and the pre-1.0 DLPack format cannot mark it so; \
                 pass it on with into_raw_versioned instead",
            ));
        }
        let inner = self.into_raw_versioned();
        // SAFETY: `inner` is a valid tensor; the copy keeps pointing at its shape
        // and strides, which live until the wrapper's deleter frees it.
        let dl = unsafe { std::ptr::read(&raw const (*inner).dl_tensor) };
        let wrapper = Box::new(WrappedVersioned {
            managed: DLManagedTensor {
                dl_tensor: dl,
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(delete_wrapped_versioned),
            },
            inner,
        });
        Ok(Box::into_raw(wrapper).cast::<DLManagedTensor>())
    }

    fn managed(&self) -> &DLManagedTensorVersioned {
        // SAFETY: `ptr` is a valid tensor that this value owns.
        unsafe { self.ptr.as_ref() }
    }

    fn dl(&self) -> &DLTensor {
        &self.managed().dl_tensor
    }

    /// The DLPack version of the struct.
    #[must_use]
    pub fn version(&self) -> DLPackVersion {
        self.managed().version
    }

    /// Where the data lives.
    #[must_use]
    pub fn device(&self) -> DLDevice {
        self.dl().device
    }

    /// The element type.
    #[must_use]
    pub fn dtype(&self) -> DLDataType {
        self.dl().dtype
    }

    /// Whether the producer forbids writing to the data.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.managed().flags & ffi::DLPACK_FLAG_BITMASK_READ_ONLY != 0
    }

    /// The dimension lengths. Empty if the producer gave none.
    #[must_use]
    pub fn shape(&self) -> &[i64] {
        let dl = self.dl();
        let ndim = usize::try_from(dl.ndim).unwrap_or(0);
        if dl.shape.is_null() || ndim == 0 {
            return &[];
        }
        // SAFETY: DLPack requires `shape` to hold `ndim` values that live as long as the tensor.
        unsafe { std::slice::from_raw_parts(dl.shape, ndim) }
    }

    /// The strides in elements, or `None` for a compact row-major array.
    #[must_use]
    pub fn strides(&self) -> Option<&[i64]> {
        let dl = self.dl();
        let ndim = usize::try_from(dl.ndim).unwrap_or(0);
        if dl.strides.is_null() || ndim == 0 {
            return None;
        }
        // SAFETY: DLPack requires non-null `strides` to hold `ndim` values that
        // live as long as the tensor.
        Some(unsafe { std::slice::from_raw_parts(dl.strides, ndim) })
    }

    /// Address of the first element: `data` plus `byte_offset`.
    #[must_use]
    pub fn data_ptr(&self) -> *const c_void {
        let dl = self.dl();
        dl.data
            .cast::<u8>()
            .cast_const()
            .wrapping_add(dl.byte_offset as usize)
            .cast()
    }

    /// Views the tensor as audio without copying.
    ///
    /// A 1-D tensor becomes mono audio and a 2-D tensor `[channels, samples]`
    /// becomes multi-channel audio. Any non-negative strides work.
    ///
    /// # Errors
    /// - [`AudioSampleError::Unsupported`] if the data is not in CPU memory,
    ///   if its type is not exactly `T`, if `T` is [`I24`](crate::I24), if a
    ///   stride is negative, or if the first element is not aligned for `T`.
    /// - [`LayoutError::DimensionMismatch`] if the tensor is not 1-D or 2-D.
    /// - [`AudioSampleError::EmptyData`] if a dimension is 0.
    /// - [`ParameterError`] if the data, shape or strides pointer is null or the
    ///   tensor is too large to address.
    pub fn as_audio<T: StandardSample>(
        &self,
        sample_rate: SampleRate,
    ) -> AudioSampleResult<AudioSamples<'_, T>> {
        const OP: &str = "DlpackTensor::as_audio";
        let dl = self.dl();
        if dl.device.device_type != ffi::K_DL_CPU {
            return Err(AudioSampleError::unsupported(
                OP,
                format!(
                    "the tensor is on device type {} (id {}), not the CPU (type {}); copy it to \
                     CPU memory first",
                    dl.device.device_type,
                    dl.device.device_id,
                    ffi::K_DL_CPU
                ),
            ));
        }
        let expected = dtype_of(T::SAMPLE_TYPE).ok_or_else(|| i24_error(OP))?;
        if dl.dtype != expected {
            return Err(AudioSampleError::unsupported(
                OP,
                format!(
                    "the tensor holds {} but {} samples were requested; request the matching \
                     sample type and convert afterwards",
                    dtype_name(dl.dtype),
                    T::LABEL
                ),
            ));
        }
        if dl.ndim != 1 && dl.ndim != 2 {
            return Err(LayoutError::dimension_mismatch(
                "1 dimension [samples] or 2 dimensions [channels, samples]",
                format!("{} dimensions", dl.ndim),
                OP,
            )
            .into());
        }
        if dl.shape.is_null() {
            return Err(ParameterError::invalid_value(
                "shape",
                "the tensor's shape pointer is null",
            )
            .into());
        }
        let shape = self.shape();
        let mut dims = [0usize; 2];
        for (dim, &len) in dims.iter_mut().zip(shape) {
            *dim = usize::try_from(len).unwrap_or(0);
            if *dim == 0 {
                return Err(AudioSampleError::empty_data(OP));
            }
        }
        let ndim = shape.len();
        let mut steps = [0usize; 2];
        match self.strides() {
            Some(strides) => {
                for (step, &s) in steps.iter_mut().zip(strides) {
                    *step = usize::try_from(s).map_err(|_| {
                        AudioSampleError::unsupported(
                            OP,
                            format!(
                                "the tensor has negative strides {strides:?}; make it contiguous \
                                 first"
                            ),
                        )
                    })?;
                }
            }
            None => {
                // Compact row-major.
                steps[ndim - 1] = 1;
                if ndim == 2 {
                    steps[0] = dims[1];
                }
            }
        }
        // The furthest element must be addressable.
        let mut last = 0usize;
        for i in 0..ndim {
            last = (dims[i] - 1)
                .checked_mul(steps[i])
                .and_then(|o| last.checked_add(o))
                .ok_or_else(too_large)?;
        }
        last.checked_add(1)
            .and_then(|n| n.checked_mul(size_of::<T>()))
            .filter(|&bytes| isize::try_from(bytes).is_ok())
            .ok_or_else(too_large)?;

        if dl.data.is_null() {
            return Err(
                ParameterError::invalid_value("data", "the tensor's data pointer is null").into(),
            );
        }
        let first = self.data_ptr().cast::<T>();
        if !first.is_aligned() {
            return Err(AudioSampleError::unsupported(
                OP,
                format!(
                    "the first element is at address {first:p}, which is not aligned to {} bytes \
                     for {}",
                    align_of::<T>(),
                    T::LABEL
                ),
            ));
        }

        let data = if ndim == 1 {
            // SAFETY: the producer guarantees `dims[0]` elements `steps[0]` apart
            // from `first`, valid while `self` lives; the checks above bound
            // the extent and alignment.
            let view =
                unsafe { ArrayView1::from_shape_ptr(Ix1(dims[0]).strides(Ix1(steps[0])), first) };
            AudioData::from_borrowed_array1(view)?
        } else {
            // SAFETY: as above, for a 2-D tensor.
            let view = unsafe {
                ArrayView2::from_shape_ptr(
                    Ix2(dims[0], dims[1]).strides(Ix2(steps[0], steps[1])),
                    first,
                )
            };
            AudioData::from_borrowed_array2(view)?
        };
        Ok(AudioSamples::new(data, sample_rate))
    }

    /// Makes owned audio from the tensor.
    ///
    /// A tensor made by [`AudioDlpack::into_dlpack`] gives its buffer back
    /// without copying. Any other tensor is copied and then deleted.
    ///
    /// # Errors
    /// As for [`as_audio`](Self::as_audio). The tensor is dropped on error.
    pub fn into_audio<T: StandardSample>(
        self,
        sample_rate: SampleRate,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        // Run every check, whatever the source.
        let copied_if_foreign = {
            let view = self.as_audio::<T>(sample_rate)?;
            if self.managed().manager_ctx.cast_const() == (&raw const EXPORT_TAG).cast() {
                None
            } else {
                Some(view.into_owned())
            }
        };
        if let Some(owned) = copied_if_foreign {
            return Ok(owned);
        }
        // The tensor was made by `into_dlpack` and `as_audio` confirmed its data
        // type is `T`, so it is an `Exported<T>`.
        let raw = self.into_raw_versioned().cast::<Exported<T>>();
        // SAFETY: see above; ownership passed here, so the box is freed once.
        let exported = unsafe { Box::from_raw(raw) };
        let Exported { array, .. } = *exported;
        let data = match array.ndim() {
            1 => array
                .into_dimensionality::<Ix1>()
                .map(AudioData::new_mono)
                .map_err(|e| AudioSampleError::unsupported("DlpackTensor::into_audio", e))??,
            _ => array
                .into_dimensionality::<Ix2>()
                .map(AudioData::new_multi)
                .map_err(|e| AudioSampleError::unsupported("DlpackTensor::into_audio", e))??,
        };
        Ok(AudioSamples::new(data, sample_rate))
    }
}

fn too_large() -> AudioSampleError {
    ParameterError::invalid_value(
        "shape",
        "the tensor's shape and strides reach past the largest addressable size",
    )
    .into()
}

/// Converts audio into a [`DlpackTensor`].
pub trait AudioDlpack {
    /// Moves the audio into a DLPack tensor.
    ///
    /// Mono audio gives shape `[samples]`; multi-channel audio gives
    /// `[channels, samples]`. Owned audio is moved without copying and keeps
    /// its strides. Borrowed audio, or audio with negative strides, is copied
    /// first. The tensor is writable and on the CPU.
    ///
    /// # Errors
    /// [`AudioSampleError::Unsupported`] for [`I24`](crate::I24) audio, which
    /// has no DLPack type.
    ///
    /// # Examples
    /// See the [module documentation](crate::dlpack).
    fn into_dlpack(self) -> AudioSampleResult<DlpackTensor>;
}

impl<T> AudioDlpack for AudioSamples<'_, T>
where
    T: StandardSample,
{
    fn into_dlpack(self) -> AudioSampleResult<DlpackTensor> {
        let dtype = dtype_of(T::SAMPLE_TYPE).ok_or_else(|| i24_error("into_dlpack"))?;
        let mut array: ArrayD<T> = match self.into_data_borrowed() {
            AudioData::Mono(m) => m.take().into_dyn(),
            AudioData::Multi(m) => m.take().into_dyn(),
        };
        if array.strides().iter().any(|&s| s < 0) {
            array = array.as_standard_layout().into_owned();
        }
        let mut shape = Vec::with_capacity(array.ndim());
        for &len in array.shape() {
            shape.push(to_i64(len, "dimension length")?);
        }
        let strides: Vec<i64> = array.strides().iter().map(|&s| s as i64).collect();
        let ndim = shape.len() as i32;

        let mut exported = Box::new(Exported {
            managed: DLManagedTensorVersioned {
                version: DLPackVersion {
                    major: ffi::DLPACK_MAJOR_VERSION,
                    minor: ffi::DLPACK_MINOR_VERSION,
                },
                manager_ctx: (&raw const EXPORT_TAG).cast_mut().cast(),
                deleter: Some(delete_exported::<T>),
                flags: 0,
                dl_tensor: DLTensor {
                    data: std::ptr::null_mut(),
                    device: DLDevice {
                        device_type: ffi::K_DL_CPU,
                        device_id: 0,
                    },
                    ndim,
                    dtype,
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
            array,
            shape,
            strides,
        });
        // Heap buffers do not move with the box, so these pointers stay valid.
        exported.managed.dl_tensor.data = exported.array.as_mut_ptr().cast();
        exported.managed.dl_tensor.shape = exported.shape.as_mut_ptr();
        exported.managed.dl_tensor.strides = exported.strides.as_mut_ptr();

        let raw = Box::into_raw(exported).cast::<DLManagedTensorVersioned>();
        // SAFETY: `raw` comes from `Box::into_raw`, so it is not null.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        Ok(DlpackTensor { ptr })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{I24, sample_rate};
    use ndarray::{Array1, Array2, Axis, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn round_trip<T: StandardSample>(values: [T; 6]) {
        let mono =
            AudioSamples::new_mono(Array1::from(values.to_vec()), sample_rate!(8000)).unwrap();
        let ptr = mono.as_slice().unwrap().as_ptr();
        let t = mono.clone().into_dlpack().unwrap();
        assert_eq!(t.shape(), &[6]);
        assert_eq!(t.strides(), Some(&[1][..]));
        assert_eq!(t.dtype(), dtype_of(T::SAMPLE_TYPE).unwrap());
        assert_eq!(t.as_audio::<T>(sample_rate!(8000)).unwrap(), mono.borrow());
        let back = t.into_audio::<T>(sample_rate!(8000)).unwrap();
        assert_eq!(back, mono);
        assert_ne!(back.as_slice().unwrap().as_ptr(), ptr); // `mono` was cloned

        let multi = AudioSamples::new_multi_channel(
            Array2::from_shape_vec((2, 3), values.to_vec()).unwrap(),
            sample_rate!(8000),
        )
        .unwrap();
        let ptr = multi.as_slice().unwrap().as_ptr();
        let expected = multi.clone();
        let t = multi.into_dlpack().unwrap();
        assert_eq!(t.shape(), &[2, 3]);
        let back = t.into_audio::<T>(sample_rate!(8000)).unwrap();
        assert_eq!(back, expected);
        assert_eq!(
            back.as_slice().unwrap().as_ptr(),
            ptr,
            "the buffer was copied"
        );
    }

    #[test]
    fn round_trips_every_dlpack_type() {
        round_trip::<u8>([0, 1, 2, 128, 254, 255]);
        round_trip::<i16>([0, 1, -1, i16::MAX, i16::MIN, 7]);
        round_trip::<i32>([0, 1, -1, i32::MAX, i32::MIN, 7]);
        round_trip::<f32>([0.0, 0.5, -0.5, 1.0, -1.0, 0.25]);
        round_trip::<f64>([0.0, 0.5, -0.5, 1.0, -1.0, 0.25]);
    }

    #[test]
    fn keeps_column_major_strides() {
        let data =
            Array2::from_shape_vec((2, 3).f(), vec![1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
        assert_eq!(data, array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(8000)).unwrap();
        let expected = audio.clone();
        let t = audio.into_dlpack().unwrap();
        assert_eq!(t.strides(), Some(&[1, 2][..]));
        assert_eq!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap(),
            expected.borrow()
        );
        assert_eq!(t.into_audio::<f32>(sample_rate!(8000)).unwrap(), expected);
    }

    #[test]
    fn copies_negative_strides() {
        let mut data = array![[1.0f64, 2.0, 3.0], [4.0, 5.0, 6.0]];
        data.invert_axis(Axis(1));
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(8000)).unwrap();
        let expected = audio.clone();
        let t = audio.into_dlpack().unwrap();
        assert!(t.strides().unwrap().iter().all(|&s| s > 0));
        assert_eq!(t.into_audio::<f64>(sample_rate!(8000)).unwrap(), expected);
    }

    #[test]
    fn copies_borrowed_audio() {
        let data = array![0.1f32, 0.2, 0.3];
        let audio = AudioSamples::new(
            AudioData::from_borrowed_array1(data.view()).unwrap(),
            sample_rate!(8000),
        );
        let t = audio.into_dlpack().unwrap();
        assert_ne!(t.data_ptr().cast::<f32>(), data.as_ptr());
        assert_eq!(
            t.as_audio::<f32>(sample_rate!(8000))
                .unwrap()
                .as_mono()
                .unwrap()
                .as_view(),
            data
        );
    }

    #[test]
    fn legacy_round_trip() {
        let audio = AudioSamples::new_mono(array![1i16, 2, 3], sample_rate!(8000)).unwrap();
        let expected = audio.clone();
        let raw = audio.into_dlpack().unwrap().into_raw_legacy().unwrap();
        // SAFETY: `raw` was just made and is handed over once.
        let t = unsafe { DlpackTensor::from_raw_legacy(raw) }.unwrap();
        assert_eq!(
            t.as_audio::<i16>(sample_rate!(8000)).unwrap(),
            expected.borrow()
        );
        // Wrapped twice, so not recognised as this crate's own: copied.
        assert_eq!(t.into_audio::<i16>(sample_rate!(8000)).unwrap(), expected);
    }

    #[test]
    fn versioned_raw_round_trip() {
        let audio = AudioSamples::new_mono(array![1.0f32, 2.0], sample_rate!(8000)).unwrap();
        let ptr = audio.as_slice().unwrap().as_ptr();
        let raw = audio.into_dlpack().unwrap().into_raw_versioned();
        // SAFETY: `raw` was just made and is handed over once.
        let t = unsafe { DlpackTensor::from_raw_versioned(raw) }.unwrap();
        let back = t.into_audio::<f32>(sample_rate!(8000)).unwrap();
        assert_eq!(back.as_slice().unwrap().as_ptr(), ptr);
    }

    /// A tensor made the way C code would, counting deleter calls.
    struct Foreign {
        data: Vec<f32>,
        shape: Vec<i64>,
        strides: Option<Vec<i64>>,
        managed: DLManagedTensorVersioned,
    }

    static DELETED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn delete_foreign(ptr: *mut DLManagedTensorVersioned) {
        // SAFETY: `manager_ctx` is the `Box<Foreign>` set in `foreign`.
        drop(unsafe { Box::from_raw((*ptr).manager_ctx.cast::<Foreign>()) });
        DELETED.fetch_add(1, Ordering::SeqCst);
    }

    fn foreign(
        data: Vec<f32>,
        shape: Vec<i64>,
        strides: Option<Vec<i64>>,
        edit: impl FnOnce(&mut DLManagedTensorVersioned),
    ) -> DlpackTensor {
        let mut f = Box::new(Foreign {
            data,
            shape,
            strides,
            managed: DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(delete_foreign),
                flags: 0,
                dl_tensor: DLTensor {
                    data: std::ptr::null_mut(),
                    device: DLDevice {
                        device_type: ffi::K_DL_CPU,
                        device_id: 0,
                    },
                    ndim: 0,
                    dtype: dtype_of(SampleType::F32).unwrap(),
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
        });
        f.managed.dl_tensor.ndim = f.shape.len() as i32;
        f.managed.dl_tensor.data = f.data.as_mut_ptr().cast();
        f.managed.dl_tensor.shape = f.shape.as_mut_ptr();
        if let Some(s) = f.strides.as_mut() {
            f.managed.dl_tensor.strides = s.as_mut_ptr();
        }
        edit(&mut f.managed);
        let raw = Box::into_raw(f);
        // SAFETY: `raw` comes from `Box::into_raw`, so it is valid.
        let managed: *mut DLManagedTensorVersioned = unsafe { &raw mut (*raw).managed };
        // SAFETY: `managed` points into the box, which lives until the deleter.
        unsafe {
            (*managed).manager_ctx = raw.cast();
            DlpackTensor::from_raw_versioned(managed)
        }
        .unwrap()
    }

    #[test]
    fn reads_foreign_tensor_with_null_strides_and_offset() {
        let before = DELETED.load(Ordering::SeqCst);
        // Skip the first element with byte_offset; view the rest as [2, 2].
        let t = foreign(vec![9.0, 1.0, 2.0, 3.0, 4.0], vec![2, 2], None, |m| {
            m.dl_tensor.byte_offset = 4;
        });
        let audio = t.as_audio::<f32>(sample_rate!(8000)).unwrap();
        assert_eq!(
            audio.as_multi_channel().unwrap().as_view(),
            array![[1.0, 2.0], [3.0, 4.0]]
        );
        let owned = t.into_audio::<f32>(sample_rate!(8000)).unwrap();
        assert_eq!(
            owned.as_multi_channel().unwrap().as_view(),
            array![[1.0, 2.0], [3.0, 4.0]]
        );
        // `foreign` tests run in parallel, so only check this one was deleted.
        assert!(DELETED.load(Ordering::SeqCst) > before);
    }

    #[test]
    fn rejects_wrong_sample_type() {
        let t = foreign(vec![1.0, 2.0], vec![2], None, |_| {});
        let err = t.as_audio::<i32>(sample_rate!(8000)).unwrap_err();
        assert!(matches!(err, AudioSampleError::Unsupported { .. }));
        assert!(err.to_string().contains("float32"));
        assert!(t.as_audio::<f64>(sample_rate!(8000)).is_err());
    }

    #[test]
    fn rejects_i24_both_ways() {
        let audio =
            AudioSamples::new_mono(array![I24::wrapping_from_i32(1)], sample_rate!(8000)).unwrap();
        assert!(matches!(
            audio.into_dlpack().unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
        let t = foreign(vec![1.0], vec![1], None, |_| {});
        assert!(matches!(
            t.as_audio::<I24>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
    }

    #[test]
    fn rejects_gpu_tensor() {
        let t = foreign(vec![1.0], vec![1], None, |m| {
            m.dl_tensor.device.device_type = ffi::K_DL_CUDA
        });
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
    }

    #[test]
    fn rejects_bad_dimensions() {
        let t = foreign(vec![1.0; 8], vec![2, 2, 2], None, |_| {});
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Layout(LayoutError::DimensionMismatch { .. })
        ));
        let t = foreign(vec![1.0], vec![2, 0], None, |_| {});
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::EmptyData { .. }
        ));
    }

    #[test]
    fn rejects_negative_strides_and_misalignment() {
        let t = foreign(vec![1.0, 2.0], vec![2], Some(vec![-1]), |_| {});
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
        let t = foreign(vec![1.0, 2.0], vec![1], None, |m| {
            m.dl_tensor.byte_offset = 2
        });
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
    }

    #[test]
    fn rejects_null_pointers_and_overflow() {
        // SAFETY: null is allowed.
        assert!(unsafe { DlpackTensor::from_raw_versioned(std::ptr::null_mut()) }.is_err());
        // SAFETY: null is allowed.
        assert!(unsafe { DlpackTensor::from_raw_legacy(std::ptr::null_mut()) }.is_err());
        let t = foreign(vec![1.0], vec![1], None, |m| {
            m.dl_tensor.data = std::ptr::null_mut()
        });
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Parameter(_)
        ));
        let t = foreign(vec![1.0], vec![i64::MAX], None, |_| {});
        assert!(matches!(
            t.as_audio::<f32>(sample_rate!(8000)).unwrap_err(),
            AudioSampleError::Parameter(_)
        ));
    }

    #[test]
    fn rejects_other_major_version_and_deletes_it() {
        let before = DELETED.load(Ordering::SeqCst);
        let f = Box::new(Foreign {
            data: vec![1.0],
            shape: vec![1],
            strides: None,
            managed: DLManagedTensorVersioned {
                version: DLPackVersion { major: 2, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(delete_foreign),
                flags: 0,
                dl_tensor: DLTensor {
                    data: std::ptr::null_mut(),
                    device: DLDevice {
                        device_type: ffi::K_DL_CPU,
                        device_id: 0,
                    },
                    ndim: 1,
                    dtype: dtype_of(SampleType::F32).unwrap(),
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
        });
        let raw = Box::into_raw(f);
        // SAFETY: `raw` comes from `Box::into_raw`, so it is valid.
        let managed: *mut DLManagedTensorVersioned = unsafe { &raw mut (*raw).managed };
        // SAFETY: `managed` points into the box, which the deleter frees.
        let result = unsafe {
            (*managed).manager_ctx = raw.cast();
            DlpackTensor::from_raw_versioned(managed)
        };
        assert!(matches!(
            result.unwrap_err(),
            AudioSampleError::Unsupported { .. }
        ));
        assert!(DELETED.load(Ordering::SeqCst) > before);
    }

    #[test]
    fn read_only_tensor_cannot_become_legacy() {
        let t = foreign(vec![1.0], vec![1], None, |m| {
            m.flags = ffi::DLPACK_FLAG_BITMASK_READ_ONLY
        });
        assert!(t.is_read_only());
        assert!(t.as_audio::<f32>(sample_rate!(8000)).is_ok());
        assert!(t.into_raw_legacy().is_err());
    }
}
