//! image-gs-rs: Image-GS (content-adaptive image representation via 2D Gaussians)
//! as one Rust binary. GPU work runs on CubeCL (CUDA, HIP/ROCm, Metal, Vulkan,
//! DirectX 12, WebGPU), with a multi-threaded CPU fallback.

pub mod config;
pub mod device;
pub mod engine;
pub mod format;
pub mod gaussians;
pub mod image_io;
pub mod init;
pub mod metrics;
pub mod sample;
pub mod train;
pub mod vis;

#[cfg(feature = "viewer")]
pub mod viewer;
