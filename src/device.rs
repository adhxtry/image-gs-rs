//! Picking a compute device. `auto` tries, in order:
//! CUDA (NVIDIA) → HIP/ROCm (AMD) → Metal (Apple, native) → Vulkan (any vendor) →
//! Metal through wgpu → DirectX 12 → any other wgpu adapter → CPU.
//!
//! Each candidate is *probed* by compiling and running a small kernel, so a machine
//! with an NVIDIA driver but no NVRTC (CUDA toolkit), or with an AMD card but no
//! ROCm, falls through to Vulkan instead of failing later.

use crate::engine::Backend;
use crate::engine::cpu::CpuBackend;
use crate::engine::gpu::GpuBackend;
use anyhow::{Result, anyhow};
use cubecl::Device;
use cubecl::device::{MetalDevice, WgpuDeviceKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Default)]
pub enum DeviceChoice {
    /// Best available: CUDA > HIP > Metal > Vulkan > DX12 > other wgpu > CPU.
    #[default]
    Auto,
    Cuda,
    Hip,
    Metal,
    Vulkan,
    Dx12,
    /// Any wgpu adapter (WebGPU's own choice of graphics API).
    Wgpu,
    /// Multi-threaded CPU (deterministic; slow for large images).
    Cpu,
}

type Candidate = (&'static str, Box<dyn Fn() -> Option<Device>>);

fn wgpu_kinds() -> [WgpuDeviceKind; 3] {
    [WgpuDeviceKind::DiscreteGpu(0), WgpuDeviceKind::IntegratedGpu(0), WgpuDeviceKind::DefaultDevice]
}

fn candidates(choice: DeviceChoice, index: usize) -> Vec<Candidate> {
    let mut v: Vec<Candidate> = Vec::new();
    let all = choice == DeviceChoice::Auto;
    if all || choice == DeviceChoice::Cuda {
        v.push(("CUDA", Box::new(move || Device::cuda(index).ok())));
    }
    if all || choice == DeviceChoice::Hip {
        v.push(("HIP", Box::new(move || Device::rocm(index).ok())));
    }
    if all || choice == DeviceChoice::Metal {
        v.push(("Metal", Box::new(|| Device::metal(MetalDevice::default()).ok())));
        v.push(("Metal (wgpu)", Box::new(|| wgpu_kinds().into_iter().find_map(|k| Device::metal_msl(k).ok()))));
    }
    if all || choice == DeviceChoice::Vulkan {
        v.push(("Vulkan", Box::new(|| wgpu_kinds().into_iter().find_map(|k| Device::vulkan(k).ok()))));
    }
    if all || choice == DeviceChoice::Dx12 {
        v.push(("DirectX 12", Box::new(|| wgpu_kinds().into_iter().find_map(|k| Device::dx12(k).ok()))));
    }
    if all || choice == DeviceChoice::Wgpu {
        v.push(("wgpu", Box::new(|| wgpu_kinds().into_iter().find_map(|k| Device::wgpu(k).ok()))));
    }
    v
}

/// Run `f`, turning a panic into `None` and keeping the panic message off stderr.
fn quietly<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> Result<T, String> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(f);
    std::panic::set_hook(prev);
    r.map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "unknown error".into())
    })
}

/// Open a backend. `index` selects among several GPUs of one runtime (CUDA/HIP).
pub fn open_backend_indexed(choice: DeviceChoice, index: usize, verbose: bool) -> Result<Box<dyn Backend>> {
    if choice == DeviceChoice::Cpu {
        return Ok(Box::new(CpuBackend::new()));
    }
    let mut errors = Vec::new();
    for (label, make) in candidates(choice, index) {
        let Some(dev) = make() else {
            errors.push(format!("{label}: not available"));
            continue;
        };
        let label_s = label.to_string();
        match quietly(move || GpuBackend::new(&dev, label_s)) {
            Ok(b) => {
                if verbose {
                    for e in &errors {
                        eprintln!("  skipped {e}");
                    }
                }
                return Ok(Box::new(b));
            }
            Err(e) => errors.push(format!("{label}: {}", e.lines().next().unwrap_or(""))),
        }
    }
    if choice == DeviceChoice::Auto {
        if verbose {
            for e in &errors {
                eprintln!("  skipped {e}");
            }
            eprintln!("  no GPU runtime worked, using the CPU");
        }
        return Ok(Box::new(CpuBackend::new()));
    }
    Err(anyhow!("device {choice:?} unavailable:\n  {}", errors.join("\n  ")))
}

pub fn open_backend(choice: DeviceChoice) -> Result<Box<dyn Backend>> {
    open_backend_indexed(choice, 0, false)
}

/// Every runtime/device that can be opened, with probe results (for `igs devices`).
pub fn report() -> Vec<(String, Result<String, String>)> {
    let mut out = Vec::new();
    for (label, make) in candidates(DeviceChoice::Auto, 0) {
        let r = match make() {
            None => Err("not available in this build or on this machine".to_string()),
            Some(dev) => {
                let l = label.to_string();
                quietly(move || GpuBackend::new(&dev, l).name()).map_err(|e| e.lines().next().unwrap_or("").to_string())
            }
        };
        out.push((label.to_string(), r));
    }
    out.push(("CPU".into(), Ok(CpuBackend::new().name())));
    out
}
