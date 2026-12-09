# image-gs-rs

[Image-GS](Image-GS.pdf) (*Content-Adaptive Image Representation via 2D Gaussians*,
SIGGRAPH 2025) as one Rust executable, `igs`. It encodes an image (or a stack of
texture maps) into N 2D Gaussians, saves them to a small `.igs` file, renders them
back at any resolution, shows them in a viewer with Gaussian visualizations, and
samples them at random UVs.

All GPU code is written once in [CubeCL](https://github.com/tracel-ai/cubecl) and
compiled at run time for whichever runtime the machine has:

| Hardware | Runtime picked by `--device auto` (first that works) |
|---|---|
| NVIDIA | **CUDA** → Vulkan → DX12 |
| AMD | **HIP/ROCm** → Vulkan → DX12 |
| Apple Silicon / Mac | **Metal** (native) → Metal via wgpu |
| Intel / anything else | Vulkan → DX12 → other wgpu backends |
| No usable GPU | multi-threaded CPU |

Every candidate is probed by compiling and running a small kernel, so a machine
whose NVIDIA driver lacks the CUDA toolkit's NVRTC, or whose AMD card lacks ROCm,
falls through to Vulkan instead of failing. `igs devices` shows what was found.
Runtimes without native float atomics (WGSL on DX12/Metal-wgpu) use a
compare-and-swap loop in the backward pass automatically.

## Build

Needs only a Rust toolchain (1.95+). No CUDA toolkit, ROCm or Vulkan SDK is needed
to build; drivers are loaded at run time.

```powershell
cargo build --release
```

The binary is `target/release/igs`. `cargo build --release --no-default-features`
leaves out the viewer window (headless servers).

To run CUDA kernels, the machine needs the NVIDIA driver plus NVRTC (part of the
CUDA toolkit); for HIP, ROCm/HIP SDK. Without them `auto` uses Vulkan, which works
on every vendor's current drivers.

`.cargo/config.toml` pins `CUDARC_CUDA_VERSION` to 13.4, the newest version the
`cudarc` crate knows; this is only the binding version (symbols load dynamically),
and is what it uses anyway when no toolkit is installed. Export the variable to
override it.

## Use

```powershell
igs encode photo.png -o photo.igs --bpp 0.5                  # fast preset (default)
igs encode photo.png -o photo.igs -n 20000 --preset quality  # reference schedule
igs encode photo.png --time-budget 5 --target-psnr 32        # stop on a goal
igs encode maps_dir -o material.igs --bpp 1                  # texture stack (1/3-ch maps)
igs encode images_dir --batch -o out_dir                     # many images, one process

igs render photo.igs -o decoded.png --height 4096            # any resolution
igs render photo.igs -o ellipses.png --vis ellipses          # ellipses|ids|centers|topk|error
igs render photo.igs -o err.png --vis error --compare photo.png

igs view photo.igs                                           # viewer
igs view photo.png                                           # encode and watch live
igs encode photo.png --view=ellipses                         # same, start in ellipse view

igs info photo.igs                                           # bpp, index size, Gaussian usage
igs sample photo.igs --uv points.txt -o colors.txt           # random-access reads
igs bench photo.igs                                          # render fps, random reads/s
igs bench --encode images_dir                                # preset timing table
igs devices
```

Global options: `--device auto|cuda|hip|metal|vulkan|dx12|wgpu|cpu`, `--gpu <index>`.

### Viewer

`V` cycles modes, `1`–`6` pick one (render, ellipses, ID colors, centers, top-K
count, error), `Space` toggles between the current visualization and the plain
render. Mouse wheel zooms around the cursor and drag pans; the view is re-rendered
at screen resolution, so zooming in shows the Gaussians, not enlarged pixels.
Hovering shows the ids, α and colors of the Gaussians that make up that pixel.
While encoding live, newly added Gaussians flash in the centers view, and the side
panel shows step, PSNR/SSIM and growth events; "save" writes the result.

## Method

The encoder follows the reference implementation (`NYU-ICL/image-gs`) and its
defaults (`cfgs/default.yaml`) exactly unless noted:

* Parameters: normalized centers, **inverse** scales (1/σ, pixels), rotation,
  unconstrained colors. No opacity.
* Rasterizer: 16×16 tiles; per pixel the K = 10 largest α = exp(−½dᵀΣ⁻¹d) are kept and
  averaged with weights α/(Σα + 1e-4). Tile lists come from a count → scan → scatter
  binning (no depth sort is needed for a top-K average). Hand-written backward:
  each pixel's top-K is stored as 16-bit positions in its tile's list, and each
  subgroup (warp) walks the union of its pixels' entries, sums every Gaussian's
  gradients across the subgroup (a reduce-scatter when the subgroup width is 32)
  and issues one atomic per parameter. Without subgroup support (e.g. DX12) every
  pixel adds its own gradients atomically. Training images are planar (one plane
  per channel); SSIM and its gradient run as two kernels in which each unit walks
  down one column of a 256×64 strip, keeping the last 11 filtered rows in registers.
* Loss `L1 + 0.1·(1 − SSIM)` (11×11 Gaussian window, σ = 1.5), Adam with
  per-parameter learning rates, gradient-guided initialization (30% uniform, 70%
  from |∇I|²), error-guided progressive growth (start at 50%, four growth steps,
  Adam reset each time), plateau LR decay and early stop.
* Reference quirks kept for parity: evaluation at integer pixel coordinates
  (`--pixel-center` fixes the half-pixel shift), the 0.1 clamp in the radius,
  residual colors for new Gaussians, the PSNR-and-SSIM improvement test.
* **Dead-Gaussian relocation (not in the reference).** Gaussians can drift off the
  image or be outcompeted everywhere; once a Gaussian is in no pixel's top-K it gets
  no gradient and is dead weight in the file (13% of the Gaussians on one test
  image). The backward pass counts how often each Gaussian is used; every 100 steps
  (until 80% of training), unused ones are moved to high-error spots with the
  growth rule and fresh Adam state, so N and the bitrate stay the same. On three
  test images at 0.5 bpp this gained +0.1 to +1.2 dB with the fast preset and +1.5 dB
  with `quality` on the worst case. `--no-relocate` turns it off (exact reference
  behavior); `relocate_every` / `relocate_until` in a config file tune it.
* `--quantize` trains with straight-through min/max quantization; files always store
  min/max-quantized codes (16 bits per attribute by default, `--bits 32` = raw
  floats), bit-packed attribute-major and zstd-compressed.

Presets (`--preset`): `quality` is the reference schedule (10k steps, growth every
500) plus relocation. `fast` (default, ~2k steps) and `balanced` (~5k) grow faster and start at half
resolution (Gaussians live in full-resolution units; the coarse phase just renders
them with σ halved).

## Layout

```
src/main.rs           CLI
src/config.rs         hyperparameters, presets
src/engine/mod.rs     Backend trait, projection, tile binning, top-K
src/engine/kernels.rs CubeCL kernels: project, scan, scatter, rasterize (+vis aux),
                      raster backward (native / CAS atomics), projection backward,
                      SSIM forward/backward, Adam, STE quantization, eval reduction
src/engine/gpu.rs     GPU backend (any CubeCL runtime)
src/engine/cpu.rs     CPU backend (rayon), the test oracle
src/device.rs         runtime selection and probing
src/train.rs          encoder loop: init, growth, schedule, stopping rules
src/init.rs           Sobel init, weighted sampling without replacement
src/metrics.rs        PSNR, SSIM (+ gradient)
src/format.rs         .igs read/write
src/vis.rs            visualization modes
src/viewer.rs         egui viewer, live encoding
src/sample.rs         random-access sampler (tile index)
tests/parity.rs       finite differences; every GPU runtime vs the CPU oracle
```

`igs info` on a `.igs` file also reports how the Gaussians are used: how many are
in no pixel's top-K (and how many of those sit outside the image), the spread of
each Gaussian's total weight, and how many tile-list entries no pixel in the tile
picks (typically over half: the 3σ bounding box over-covers rotated, elongated
Gaussians; they cost forward-pass time but no bits).
Dropping them with an exact ellipse-vs-tile test was tried and removed: the top-K
average gives a pixel reached only by faint far tails their full color, fits rely on
that, and quality fell 0.2 to 4 dB, worse than simply training fewer steps.

## Profiling

`IGS_PROFILE=1` makes the GPU backend wait after every phase of a training step
and print the time per phase when it exits (this slows the run a little).
`cargo build --profile fastrel` is an optimized build without fat LTO, for quicker
rebuilds while working on kernels.

Measured on an RTX 3050 Laptop GPU (CUDA), 2048×2048 image, 0.5 bpp (16384
Gaussians), fast preset: 2000 steps in about 24 s (23 s with `--no-relocate`), 32.9 dB PSNR;
70.6 s before the backward, raster and SSIM rewrites.

## Tests

```powershell
cargo test --release
```

`tests/parity.rs` checks CPU gradients against finite differences and compares the
forward pass (all visualization aux modes, resized and pixel-center views),
gradients (with and without STE quantization), eval metrics and Adam steps of
every GPU runtime that opens on the machine against the CPU backend.
`IGS_WIDE_TOPK=1`, `IGS_NO_RS=1` and `IGS_NO_PLANE=1` force the 32-bit top-K
storage, plain subgroup sums and the no-subgroup backward, so each path can be
tested on one machine.

## Not done yet

The plan's golden test against reference-exported tensors and the ≥10-image parity
run need the Python reference installed; the `--no-topk-norm` ablation and a GPU
random-access sampler (the CPU one is in `sample.rs`) are not implemented.
