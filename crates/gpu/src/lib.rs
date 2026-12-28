//! GPU capability negotiation and diagnostics.
//!
//! Nothing outside this crate should assume a feature is present: features are requested only
//! when reported, and every optional path has a portable fallback.

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct AdapterReport {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub max_texture_dimension_2d: u32,
    pub max_texture_array_layers: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub features: String,
    /// Derived: can hold an 8K working texture without tiling.
    pub supports_8k_textures: bool,
    /// Derived: timestamp queries for GPU profiling.
    pub supports_timestamps: bool,
}

impl AdapterReport {
    pub fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features();
        AdapterReport {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            driver_info: info.driver_info,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_texture_array_layers: limits.max_texture_array_layers,
            #[allow(clippy::unnecessary_cast)]
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size as u64,
            max_buffer_size: limits.max_buffer_size,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            features: format!("{features:?}"),
            supports_8k_textures: limits.max_texture_dimension_2d >= 8192,
            supports_timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }
}

/// Enumerates every adapter on every backend available on this platform.
pub fn probe_all() -> Vec<AdapterReport> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .iter()
        .map(AdapterReport::from_adapter)
        .collect()
}

/// Limits this application requests: the adapter's own limits, so large textures and buffers
/// are usable where the hardware allows. Code must still check sizes against these values.
pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    adapter.limits()
}

/// Optional features to enable when present.
pub fn optional_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::FLOAT32_FILTERABLE)
}

/// The instance descriptor Cadmium uses: the environment's backend and flag overrides.
///
/// wgpu's memory budget thresholds are deliberately not set: on Vulkan they apply to every
/// memory heap, including the small host-visible one, and then refuse ordinary allocations long
/// before the card is full. Running out of memory is caught where it happens instead (see
/// [`out_of_memory_during`] and [`GpuErrors`]).
pub fn instance_descriptor() -> wgpu::InstanceDescriptor {
    wgpu::InstanceDescriptor::new_without_display_handle_from_env()
}

/// GPU errors no error scope caught. wgpu's default turns them into a panic (ending the app);
/// [`GpuErrors::catch`] collects them instead, for the application to report.
#[derive(Debug, Clone, Default)]
pub struct GpuErrors {
    inner: std::sync::Arc<std::sync::Mutex<Vec<GpuError>>>,
}

/// One uncaught GPU error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuError {
    /// The device ran out of memory (otherwise a validation or internal error).
    pub out_of_memory: bool,
    pub message: String,
}

/// Most errors kept between two [`GpuErrors::take`] calls (a broken resource used every frame
/// would otherwise grow the list without end).
const MAX_KEPT_ERRORS: usize = 64;

impl GpuErrors {
    /// Installs the collector as `device`'s handler for uncaught errors.
    pub fn catch(device: &wgpu::Device) -> GpuErrors {
        let errors = GpuErrors::default();
        let sink = errors.clone();
        device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
            log::error!("GPU error: {e}");
            sink.push(GpuError {
                out_of_memory: matches!(e, wgpu::Error::OutOfMemory { .. }),
                message: e.to_string(),
            });
        }));
        errors
    }

    fn push(&self, error: GpuError) {
        let mut list = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if list.len() < MAX_KEPT_ERRORS && !list.contains(&error) {
            list.push(error);
        }
    }

    /// The errors since the last call.
    pub fn take(&self) -> Vec<GpuError> {
        std::mem::take(&mut *self.inner.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

/// Runs `f`, returning whether the device ran out of memory meanwhile (on this thread's work).
/// The error is caught here, so it does not reach the uncaught-error handler.
pub fn out_of_memory_during<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, bool) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let value = f();
    let error = pollster::block_on(scope.pop());
    if let Some(e) = &error {
        log::warn!("GPU out of memory: {e}");
    }
    (value, error.is_some())
}

/// The environment variable that lets tests use the graphics card (see [`test_device`]).
pub const GPU_TESTS_VARIABLE: &str = "CADMIUM_GPU_TESTS";

/// Whether tests may use the graphics card: only when [`GPU_TESTS_VARIABLE`] is set (to
/// anything but `0`).
pub fn gpu_tests_enabled() -> bool {
    std::env::var_os(GPU_TESTS_VARIABLE).is_some_and(|v| !v.is_empty() && v != "0")
}

/// A headless device for a test, or `None` (the test then skips itself): when there is no
/// adapter, and **unless the tests were asked to use the graphics card** by setting
/// `CADMIUM_GPU_TESTS=1`. GPU tests load the card heavily (they have frozen a desktop), so a
/// plain `cargo test` must never run them by accident.
pub fn test_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    if !gpu_tests_enabled() {
        return None;
    }
    headless_device()
}

/// Creates a headless device for compute (the headless tools; tests use [`test_device`]).
pub fn headless_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let desc = wgpu::DeviceDescriptor {
        label: Some("cadmium headless"),
        required_features: optional_features(&adapter),
        required_limits: required_limits(&adapter),
        ..Default::default()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).ok()?;
    Some((adapter, device, queue))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests never reach the graphics card unless they were asked to (the variable is not set
    /// in an ordinary `cargo test`).
    #[test]
    fn tests_get_no_device_unless_asked() {
        if std::env::var_os(GPU_TESTS_VARIABLE).is_none() {
            assert!(!gpu_tests_enabled());
            assert!(test_device().is_none());
        }
    }
}
