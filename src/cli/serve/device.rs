//! `--device` left out (#1233): CUDA when this binary was built with it and the driver shows a
//! device, else the CPU. An explicit `--device` is taken as given, without asking the driver.

use super::{DeviceArg, ModelArgs};

/// The device `--device` resolves to: `given` when set, else `cuda` when the binary has CUDA
/// (`cuda_built`) and `cuda_devices` finds at least one device, else `cpu`. `cuda_devices` is
/// only called when it decides.
pub(super) fn pick(
    given: Option<DeviceArg>,
    cuda_built: bool,
    cuda_devices: impl FnOnce() -> usize,
) -> DeviceArg {
    match given {
        Some(d) => d,
        None if cuda_built && cuda_devices() > 0 => DeviceArg::Cuda,
        None => DeviceArg::Cpu,
    }
}

/// The CUDA devices the driver shows (after `CUDA_VISIBLE_DEVICES`); 0 without the `cuda`
/// feature. Creates no context.
fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        legion::residency::cuda::device_count()
    }
    #[cfg(not(feature = "cuda"))]
    0
}

impl ModelArgs {
    /// Fills [`ModelArgs::device`] from `--device` (see [`pick`]).
    pub(in crate::cli) fn resolve_device(&mut self) {
        self.device = pick(self.device_flag, cfg!(feature = "cuda"), cuda_device_count);
        self.device_auto = self.device_flag.is_none();
    }

    /// One log line naming the device when [`Self::resolve_device`] picked it.
    pub(in crate::cli) fn log_device(&self) {
        if self.device_auto {
            let name = match self.device {
                DeviceArg::Cpu => "cpu",
                DeviceArg::Cuda => "cuda",
            };
            tracing::info!(
                "device: {name} (no --device given: {})",
                match self.device {
                    DeviceArg::Cuda => "a CUDA device is present",
                    DeviceArg::Cpu if cfg!(feature = "cuda") => "no CUDA device found",
                    DeviceArg::Cpu => "this build has no CUDA",
                }
            );
        }
    }
}

#[cfg(test)]
mod tests;
