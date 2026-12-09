# image-gs-rs: Image-GS in one Rust binary (Burn)

This plan goes with the Image-GS paper (*Image-GS: Content-Adaptive Image Representation via 2D Gaussians*, SIGGRAPH 2025). The paper explains **why** the method works. This file says **how** to rebuild it in Rust with [Burn](https://burn.dev) as one self-contained executable. It also lists every detail of the reference code (`NYU-ICL/image-gs` + its gsplat fork) that the paper leaves out but that affects the results.

Reference source used for this plan: `texbench/third_party/image-gs` (`model.py`, `cfgs/default.yaml`, `gsplat/gsplat/cuda/csrc/{foward2d.cu,forward.cu,backward.cu,helpers.cuh,config.h}`).

---

## 1. Goal and scope

**Deliverable:** one binary, `igs`, that runs on any GPU through wgpu (Vulkan / Metal / DX12), and optionally on CUDA. It needs no Python, no CUDA toolkit and no runtime downloads. It has two main parts, and both are required:

1. **A fast encoder (image → Gaussian splats).** `igs encode` turns an image or texture stack into N 2D Gaussians and saves them to a small `.igs` file. Speed is a main goal, not an afterthought: the default is a fast preset that stops at a time or quality target, while the reference's full 10k-step fit stays available as the `quality` preset (§3.10).
2. **A renderer with a Gaussian visualization toggle.** `igs view` opens a window that shows the decoded image. One key or button switches between the normal render and views that show the Gaussians themselves (ellipse outlines, per-Gaussian ID colors, centers). `igs render --vis <mode>` writes the same views to a PNG without a window (§5.5).

It can also sample the Gaussians at random points (the texture use case).

**In scope (v1)**
- Fitting: gradient-guided start, top-K normalized tiled rasterizer with its own backward pass, L1 + SSIM loss, Adam, error-guided progressive growth, plateau LR decay with early stop.
- Bit-precision control: STE quantization during training, packed quantized file format.
- Rendering at any resolution (the paper's upsampling / "render_height" mode).
- Texture stacks: 1 to 12 channels, made from several 1- or 3-channel maps that share one set of Gaussians.
- Metrics: PSNR, SSIM, bpp / bppc reporting.
- Encoder speed presets (`fast` default, `balanced`, `quality` = reference), `--time-budget` and `--target-psnr` stopping (§3.10).
- Interactive viewer (`igs view`) with a visualization toggle, zoom/pan, and a live view of an encode in progress (§5.5).
- Random-access sampling (`igs sample`): per-tile Gaussian lists, top-K per query point. This is the texture use case.

**Out of scope (v1, possible later):** saliency start (needs EML-Net weights), LPIPS / FLIP / MS-SSIM (LPIPS could come later through `burn-import` ONNX), the no-tiles rasterizer, matplotlib-style plots of Gaussian positions (the viewer replaces them).

**Success criteria**
1. **Parity:** on the same images, bpp and step count, mean PSNR is within ±0.2 dB of the reference and SSIM within ±0.003. Seeds differ, so compare averages over ≥10 images, not single runs.
2. **Gradient correctness:** the custom backward matches finite differences and Burn's autodiff of a dense tensor-op version (§7).
3. **Speed (quality preset):** a 2K image at 10k steps fits in at most 2× the reference's wall time on the same GPU (CUDA backend), and works on wgpu.
4. **Speed (fast preset, the default):** a 2048×2048 RGB image at 0.5 bpp encodes in **≤ 10 s** on a current desktop GPU (RTX 3060 class or better) and gets within **1 dB PSNR** of the quality preset. A 512×512 image encodes in ≤ 2 s. These numbers are starting targets: measure them in M3/M7 and adjust once, then keep them as regression checks.
5. **Viewer:** `igs view` shows a 2K `.igs` file at ≥ 30 fps on the same GPU, and switching visualization mode takes effect on the next frame.
6. **One file:** `cargo build --release` gives one executable with no sidecar files.

---

## 2. Why Rust + Burn fits

- Burn's **`Autodiff<B>`** decorator gives reverse-mode autodiff over any backend. Only the rasterizer needs a hand-written backward. Projection (scale/rot → conic) and the loss are ordinary tensor ops, so autodiff covers them for free.
- **CubeCL** (Burn's kernel language, `#[cube]` Rust functions) compiles one kernel source to WGSL, CUDA and others at runtime. So one source serves every GPU, and kernels are built into the binary as Rust code. No `.cu` files and no nvcc.
- Burn's examples `custom-wgpu-kernel` / `custom-cubecl-kernel` show exactly the pattern we need: a backend extension trait + a custom `Backward` op for `Autodiff<B>`.
- **Prior art:** [Brush](https://github.com/ArthurBrussee/brush) is a 3D Gaussian splatting trainer in Rust on Burn + CubeCL/wgpu. Read its rasterizer for tile binning, prefix sums, sorting and atomic gradient accumulation on wgpu before writing ours. Ours is simpler (2D, no depth order, no alpha blending).

Pin Burn to one exact version in `Cargo.toml`. Its custom-kernel and autodiff extension APIs change between minor releases.

---

## 3. The method, exactly as the reference code does it

Notation: image H×W with C channels, values in [0,1]. N Gaussians, tile size 16×16, K = 10.

### 3.1 Parameters (all f32, trainable)

| Name | Shape | Meaning | Start value |
|---|---|---|---|
| `xy` | N×2 | center, normalized [0,1] (x = column, y = row) | sampled pixel centers (§3.4) |
| `scale` | N×2 | **inverse** std. dev. in pixels (`1/σ`), default mode | `1/init_scale` = 0.2 |
| `rot` | N×1 | angle in radians, unconstrained | 0 |
| `feat` | N×C | color per channel, **unconstrained** (no sigmoid) | image color at `xy` |

There is no opacity parameter and no 1/(2π) factor.

### 3.2 Projection (per Gaussian, plain tensor ops → autodiff)

```
center_px = (xy.x * W, xy.y * H)
σ          = 1 / scale                       # inverse-scale mode
R          = [[cosθ, −sinθ], [sinθ, cosθ]]
M          = R · diag(σx, σy)
Σ          = M Mᵀ          -> (a, b, c) upper triangle
det        = a c − b²      (skip Gaussian if det == 0)
conic      = (c/det, −b/det, a/det)          # Σ⁻¹ upper triangle
mid        = (a + c)/2
λmax       = mid + sqrt(max(0.1, mid² − det))   # note the 0.1 clamp (quirk)
radius     = ceil(3 · sqrt(λmax))               # in pixels, integer
tile bbox  = tiles covered by [center ± radius], clamped to the tile grid
```

Bonus of the inverse-scale mode: `conic = R · diag(scale²) · Rᵀ` directly, with no division. Use that form in the differentiable path. Radius and tile bbox are **not differentiable**. Compute them on detached tensors.

### 3.3 Rasterization with top-K normalization (custom op)

For pixel (i, j), the reference evaluates at **integer** coordinates `p = (j, i)`, not at pixel centers (see quirk Q1):

```
Δ     = center_px − p
s     = ½(conic.x Δx² + conic.z Δy²) + conic.y Δx Δy
skip if s < 0, NaN or Inf
α     = exp(−s)
```

Over all Gaussians in the pixel's tile list, keep the **K = 10 largest α**. Rule: fill empty slots first. After that, replace the current minimum only if the new α is **strictly greater**. Then:

```
D      = Σ_k α_k + EPS        (EPS = 1e-4)
out_c  = Σ_k feat[g_k, c] · α_k / D
```

Also store `pixel_topk[pix, k]` (Gaussian ids, −1 = empty) for the backward pass.

**Backward** (per pixel, given upstream `v_out[c]`):

```
v_feat[g_k, c]  += (α_k / D) · v_out[c]
v_n_k            = Σ_c feat[g_k, c] · v_out[c]            # d L / d(normalized weight)
v_α_l            = v_n_l / D  −  Σ_k (α_k · v_n_k) / D²     # with D including EPS
v_s_l            = −α_l · v_α_l
v_conic[g_l]    += v_s_l · (½Δx², ΔxΔy, ½Δy²)
v_center[g_l]   += v_s_l · (conic.x Δx + conic.y Δy, conic.y Δx + conic.z Δy)
```

The kernel returns grads with respect to `center_px`, `conic` and `feat`. Burn's autodiff then carries them back through §3.2 to `xy`, `scale`, `rot`.

**Tile ordering does not matter.** The output is a top-K weighted average, not front-to-back alpha blending, so tile lists need **no depth sort**. Counting-sort binning (count → exclusive scan → scatter) is enough. The reference sorts by a (tile, depth) key, which is wasted work for 2D.

### 3.4 Start (gradient-guided)

1. Sobel per channel: `gy, gx`. Then the L2 norm across channels, separately for each direction (`gy = ‖gy_c‖₂`, `gx = ‖gx_c‖₂`).
2. `g = hypot(gy, gx)`, `g /= max(g)`, `p = g²`, `p /= Σp`.
3. 30% of Gaussians (`init_random_ratio`) get uniform random pixels. The other 70% are drawn from `p`. Each draw is **without replacement** inside its own group.
4. `xy` = the chosen pixel **centers** `((j+0.5)/W, (i+0.5)/H)`.
5. `feat` = bilinear sample of the image at `xy`, which equals the pixel value at a pixel center.

Sampling without replacement from a 4M-entry distribution: use the Efraimidis–Spirakis method on the CPU (key = u^(1/p), take the top-n). Use a seeded `rand_chacha` RNG.

### 3.5 Error-guided progressive optimization

- Start with `ceil(0.5 · N)` Gaussians (`initial_ratio`).
- Every `add_steps = 500` steps, while count < N, add `ceil((N − N₀) / add_times)` with `add_times = 4`:
  1. Render the current image, clamp to [0,1] (and apply gamma, which is 1).
  2. Blur the target with a Gaussian kernel of size `k = round(sqrt(H·W) // 400)`. If k ≥ 1: `k = max(3, k)`, made odd. σ uses the torchvision default `0.3·((k−1)·0.5 − 1) + 0.8`. Skip the blur if k = 0.
  3. `diff = blur(gt) − render` (per channel). `err = (mean_c |diff|)²`, normalized to a probability.
  4. Sample new pixel positions from `err` without replacement.
  5. New Gaussians: `xy` = pixel centers, `scale = 1/init_scale`, `rot = 0`, **`feat = diff` at that pixel** (the residual, not the target color — quirk Q5).
  6. **Reset the Adam state** for all parameters. The reference builds a new optimizer, so moments and step count restart at 0 and the LRs go back to their base values.
- `max_steps` is raised to at least `add_steps·add_times + post_min_steps` = 5000.

### 3.6 Loss, optimizer, schedule

- `loss = 1.0·L1(render, gt) + 0.1·(1 − SSIM(render, gt))`. L2 weight is 0 by default but supported. The render is **not clamped** in the loss.
- SSIM matches `fused_ssim`: 11×11 Gaussian window with σ = 1.5, C1 = 0.01², C2 = 0.03², zero "same" padding, mean over the map. Build it from depthwise `conv2d` in Burn (separable: two 1D passes) so autodiff handles it.
- Adam (β = 0.9, 0.999, ε = 1e-8, no weight decay) with **per-parameter LRs**: pos 5e-4, scale 2e-3, rot 2e-3, feat 5e-3.
- Eval every 100 steps (PSNR + SSIM on the clamped render). The schedule only starts once all N Gaussians exist:
  - An eval counts as an improvement only if **both** `psnr > best_psnr + 0.1` **and** `ssim > best_ssim + 1e-3`. Otherwise add 100 to `no_improvement_steps`.
  - At 1000 steps without improvement: divide all LRs by 10 (`decay_ratio`). The 2nd time (`max_decay_times = 1`), **stop**.
- Default `max_steps = 10000`.

### 3.7 Bitrate and quantization

- Bits per Gaussian: `2·pos_bits + 2·scale_bits + rot_bits + C·feat_bits` (default 16 each).
- `N = floor(target_bpp · H · W / bits_per_gaussian)` when the user gives `--bpp` instead of `--num-gaussians`.
- STE quantization (only with `--quantize`, which is **off** by default in the reference): per **whole tensor**, `min..max` mapped to `[0, 2^bits − 1]`, round, dequantize. In the forward pass `x + stopgrad(dq(x) − x)`. Apply it to `xy`, `scale`, `rot`, `feat` before projection. In Burn: `x.clone() + (dq - x).detach()`.
- The saved file stores the integer codes plus per-tensor (min, max). The paper's bpp **does not count** the tile index or any header. Report both "paper bpp" (Gaussians only) and "file bpp" (actual bytes × 8 / pixels).

### 3.8 Image I/O conventions

- 8-bit PNG/JPG → `/255`. 16-bit PNG → `/65535`. Record the bit depth for the "uncompressed" size report.
- `gamma = 1.0` (no linearization). Keep the option, but default to 1.
- Texture stack = a directory. Load the files in sorted order, require 1- or 3-channel maps of the same size, and join their channels (C ≤ 12, the reference `MAX_CHANNELS`).
- Rendering at another height `H'`: `ratio = H'/H`, `W' = round(ratio·W)`, scale σ by `ratio` (i.e. `scale / ratio` in inverse mode). Positions stay normalized.

### 3.9 Reference quirks to copy (behind `--parity` where they look like bugs)

| # | Quirk | Default in igs |
|---|---|---|
| Q1 | Positions start at pixel centers `(j+0.5)`, but the rasterizer evaluates at `(j)`. That is a half-pixel shift. | Copy it (parity). Add `--pixel-center` for the fixed version and measure the difference. |
| Q2 | `max(0.1, mid² − det)` clamp in the radius, so very thin Gaussians get a too-large radius. | Copy it. |
| Q3 | Colors and render are unconstrained during training. Clamp only for eval and output. | Copy it. |
| Q4 | Adam is reset on every growth step. | Copy it. |
| Q5 | New Gaussians start with the residual as color, not the target color. | Copy it. |
| Q6 | The improvement test needs both PSNR and SSIM to improve. | Copy it. |
| Q7 | Top-K ties: a new α replaces the minimum only if strictly greater. Slot order depends on list order. | Copy it. Our list order differs (no depth sort), so ties can resolve differently, which is fine. |

### 3.10 Fast encoding (required)

The reference spends its time in two places: the number of steps (5000–10000) and the cost of each step (binning + forward + backward + SSIM, plus a GPU→CPU sync at every eval). The encoder must cut both. Everything below changes speed only. The `quality` preset turns all of it off and must still match the reference (§1 criterion 1).

**Fewer steps**
- **Presets.** Starting values, to be tuned with a sweep in M7:

  | Preset | max_steps | add_steps × add_times | post_min_steps | coarse-to-fine | Use |
  |---|---|---|---|---|---|
  | `fast` (default) | 2000 | 200 × 4 | 1000 | yes | interactive use, batch encoding |
  | `balanced` | 5000 | 400 × 4 | 2000 | yes | |
  | `quality` | 10000 | 500 × 4 | 3000 | no | parity with the paper |

- **Stop on a target.** `--time-budget 5s` and `--target-psnr 32` stop the run as soon as the goal is met. If a time budget would end the run while Gaussians are still being added, add all the remaining ones at once, so the file always has the requested N (and the requested bpp).
- **Coarse-to-fine.** Run the first part of the fit at half resolution (a step costs about ¼), then continue at full resolution. Positions are already normalized, so moving up only means scaling σ by 2, the same rule as `render --height` (§3.8). The gradient map, start positions and growth error maps are computed at the resolution in use.
- **Later option (v2):** a learned feed-forward start like Instant-GI, followed by a short fit. In our texbench experiments this hybrid led early in a fit but lost 2–3 dB on smooth photos at the end, so it fits the `fast` preset but not `quality`.

**Cheaper steps**
- No GPU→CPU sync inside the step: keep the loss and the eval metrics on the GPU and read them back only every `eval_steps`. Size the intersection buffer by capacity instead of reading `M` back each step (§5.1).
- Reuse buffers across steps. Allocate again only when N changes (4 times per fit).
- Fuse small kernels where it pays: projection + bbox + tile count in one kernel, and the L1 loss gradient into the SSIM backward.
- Measure, then decide whether the `fast` preset may use L1 only for its first steps (SSIM costs several conv passes). Turn this on only if the sweep shows it costs < 0.1 dB.
- Encoding a directory of images processes them one after another in one process, so kernels compile once and buffers are reused.

**Report speed every run.** `igs encode` prints wall time, steps, time per step split into bin / forward / backward / loss, and the final PSNR/SSIM. `igs bench --encode` runs a fixed image set at all three presets and writes a table, so speed regressions show up.

---

## 4. Program structure

One crate, one binary. Modules (each a file under `src/`):

```
src/
  main.rs          clap CLI, backend selection, subcommand dispatch
  config.rs        FitConfig (all §3 hyperparameters, defaults = default.yaml), TOML load/save
  image_io.rs      load/save PNG/JPG/16-bit, stacks, gamma, to/from Tensor<B,3>
  model.rs         GaussianSet<B> { xy, scale, rot, feat }, grow(), quantize_ste()
  project.rs       §3.2 in Burn tensor ops: conic (differentiable) + radius/bbox (detached)
  binning.rs       tile counts, exclusive scan, scatter → CSR tile lists (non-diff)
  raster/
    mod.rs         SplatBackend trait + Autodiff<B> impl (custom Backward)
    cube.rs        CubeCL kernels: forward top-K, backward (GPU)
    cpu.rs         scalar + rayon version (NdArray backend, test oracle)
    dense.rs       dense tensor-op version (tiny images only, autodiff oracle)
  loss.rs          L1, L2, SSIM (separable conv), PSNR
  init.rs          Sobel, gradient map, weighted sampling w/o replacement, color init
  train.rs         encoder loop, progressive growth, LR schedule, early stop, checkpoints
  presets.rs       fast / balanced / quality presets, time-budget and target-PSNR stopping, coarse-to-fine
  adam.rs          own Adam over raw tensors (per-param LR, reset, resize)
  format.rs        .igs file read/write (quantized, zstd)
  vis.rs           visualization kernels: ellipses, ID colors, centers, top-K count, error (§5.5)
  viewer/
    mod.rs         eframe app: window, side panel, key bindings, zoom/pan, hover tooltip
    live.rs        worker thread for live encode, parameter snapshots → viewer
  sample.rs        random-access sampler (CPU + GPU kernel)
  bench.rs         timing helpers, `bench --encode` preset table
```

**Why our own Adam?** Burn's optimizers work on `Module`s with one LR per `step`. We need four LRs, a full state reset on growth, and tensors that change size. Adam over four raw tensors is about 40 lines and avoids fighting the module system. Keep the parameters as plain `Tensor<Autodiff<B>, 2>` marked `require_grad()`, read the grads with `tensor.grad(&grads)`, and rebuild new leaf tensors after each update.

### 4.1 Backend extension (the key Burn piece)

```rust
pub trait SplatBackend: Backend {
    /// Returns (image [H*W, C], pixel_topk [H*W, K] i32)
    fn rasterize_fwd(xys: FloatTensor<Self>, conics: FloatTensor<Self>, feat: FloatTensor<Self>,
                     tiles: &TileLists<Self>, h: usize, w: usize) -> (FloatTensor<Self>, IntTensor<Self>);
    /// Returns (v_xy, v_conic, v_feat)
    fn rasterize_bwd(xys, conics, feat, pixel_topk, v_out, h, w)
                     -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    fn bin_tiles(xys, radii, h, w) -> TileLists<Self>;
}
impl<R: CubeRuntime, F, I, BT> SplatBackend for CubeBackend<R, F, I, BT> { /* cube.rs */ }
impl SplatBackend for NdArray { /* cpu.rs */ }
impl<B: SplatBackend, C: CheckpointStrategy> SplatBackend for Autodiff<B, C> {
    // forward: call B::rasterize_fwd, register a Backward op with 3 parents
    // (xys, conics, feat). Its state = (xys, conics, feat, pixel_topk, h, w);
    // backward: call B::rasterize_bwd and register the 3 grads.
}
```

Follow the structure of Burn's `examples/custom-cubecl-kernel` (`Backward<B, 3>`, `OpsKind::Tracked/UnTracked`, `ops.state`, `grads.consume/register`).

### 4.2 Backend features

```toml
[features]
default = ["wgpu"]
wgpu    = ["burn/wgpu"]       # Vulkan / Metal / DX12, runs on any GPU
cuda    = ["burn/cuda"]       # NVIDIA, native float atomics, fastest
cpu     = ["burn/ndarray"]    # always compiled in for tests and --device cpu
```

`main.rs` picks the backend at runtime with `--device {wgpu,cuda,cpu}` and calls a generic `run::<B>()`. Release profile: `lto = "fat"`, `codegen-units = 1`, `strip = true`.

### 4.3 Crates

`burn` (+ `burn-cubecl`/`cubecl` for kernels), `clap` (derive), `image` (png/jpeg, 16-bit), `rand` + `rand_chacha`, `rayon`, `serde` + `toml`, `zstd`, `bytemuck`, `indicatif`, `eframe`/`egui` (wgpu renderer, for `igs view`), `crossbeam-channel` (encoder → viewer), `tracing` + `tracing-subscriber`, `anyhow`. Dev: `approx`, `proptest`.

---

## 5. GPU kernels (CubeCL)

### 5.1 Binning (every step, about 4 small launches)

1. **Count:** one thread per Gaussian. Write `tiles_hit[g]` from its bbox (0 if radius = 0 or det = 0).
2. **Scan:** exclusive prefix sum of `tiles_hit` → `g_offset[g]` and the total `M`. Use Burn's `cumsum` if the pinned version has it, otherwise a CubeCL block scan.
3. **Per-tile count:** one thread per Gaussian, `atomicAdd(tile_count[t], 1)` for each covered tile. **Scan** → `tile_offset[t]`.
4. **Scatter:** one thread per Gaussian, for each covered tile `slot = tile_offset[t] + atomicAdd(cursor[t], 1)`, `ids[slot] = g`.

No sort is needed (§3.3). Read `M` back to the host once per step to size `ids` (a small sync), or keep one buffer with a capacity that grows when full.

### 5.2 Forward

Like the reference `nd_rasterize_forward_topk_norm`: one 16×16 cube per tile, one unit per pixel. Load batches of 256 (id, center, conic) into `SharedMemory`, `sync_cube()`, then keep top-K in registers (K = 10, fixed by `comptime`). Then normalize, write `out[pix, c]` and `pixel_topk[pix, k]`. C is a `comptime` value, so the color loop unrolls.

### 5.3 Backward and the float-atomics problem

The backward runs per pixel and **scatters** into per-Gaussian grads, which needs float atomic adds.

- **CUDA backend:** native `atomicAdd(f32)`. Easy.
- **wgpu:** WGSL has no float atomics in the core spec. Options, in order:
  1. Use the adapter's float-atomic feature (`SHADER_FLOAT32_ATOMIC`) when present (many Vulkan/Metal drivers).
  2. Fallback: CAS loop on `atomic<u32>` with bitcast. Correct everywhere, slower under contention.
  3. Reduce contention first: within a tile, pixels hit the same Gaussians, so sum in subgroups (`subgroupAdd`, where it exists) before the global atomic.

  See how Brush does it and copy what works. Put it behind one `atomic_add_f32` `#[cube]` helper so the choice is in one place.
- Atomic sums are not deterministic run to run. `--device cpu` is the deterministic path.
- Memory: `pixel_topk` is H·W·K·4 B (160 MB at 2048²). Option for later: recompute the top-K in the backward pass instead of storing it.

### 5.4 Random-access sampler

`igs sample` takes a list of UV points. For each point: tile lookup → walk that tile's list → top-K → weighted color. The same code as the forward pass with one thread per query instead of per pixel. Build the index once with the binning code and store it in memory (optionally in the file, §6). This serves the texture-streaming use case. Report reads per pixel and index size, because the paper's bpp ignores them.

### 5.5 Renderer with a Gaussian visualization toggle (required)

`igs view file.igs` opens a window. `igs view image.png` encodes first (fast preset) and shows the result as it trains. All modes use the same projection + binning as the normal render. Only the last kernel differs.

**Modes** (key `V` cycles them, keys `1`–`6` pick one, a combo box in the side panel does the same):

| # | Mode | How it is drawn |
|---|---|---|
| 1 | **Render** | The normal top-K render (§3.3), clamped to [0,1]. |
| 2 | **Ellipses** | The render, dimmed, with each Gaussian's outline drawn on top. A pixel is on the outline when `s` (§3.3) is within a thin band around the chosen contour (default 1σ, i.e. `s ≈ 0.5`; slider for 1σ/2σ/3σ). The band width is scaled by the gradient of `s` so lines stay about 1 px wide at any zoom. |
| 3 | **ID colors** | The same render, but each Gaussian's color is replaced by a fixed random color from a hash of its id. This is the reference's `vis_feat` view and shows each Gaussian's area of influence. |
| 4 | **Centers** | The render with a dot at each Gaussian center, colored by its own `feat`. |
| 5 | **Top-K count** | Heatmap of how many of the K slots are used per pixel. Shows where Gaussians are sparse. |
| 6 | **Error** | `|render − original|` heatmap, when the original image is available (`--compare` or when encoding live). |

**Toggle and controls**
- `V`: cycle modes. `Space`: switch between the current visualization and the plain render, the quick "toggle" for comparing.
- Side panel: mode, outline contour, overlay opacity, "only show Gaussians under the cursor", channel / map selector for texture stacks.
- Mouse wheel zooms, drag pans. The view renders at screen resolution through the same rule as `render --height` (§3.8), so zooming in shows the Gaussians, not enlarged pixels.
- Hover tooltip: the ids, α and colors of the K Gaussians that make up the pixel under the cursor.
- While encoding live: step, Gaussian count, PSNR, and the growth events. Newly added Gaussians flash in the Ellipses and Centers modes.

**Headless use:** `igs render file.igs --vis ellipses|ids|centers|topk|error -o out.png` writes any mode to a file, for papers, tests and CI.

**Implementation**
- Window and UI: `eframe`/`egui` on its wgpu backend, so the binary has no extra graphics dependency.
- First version: render with Burn into a tensor, read it back, upload it as an egui texture. Simple, and fast enough for a static `.igs` at ≥ 30 fps at screen size.
- Upgrade if needed: create Burn's wgpu backend on the same `wgpu::Device` that egui uses, and draw straight from Burn's output buffer, so nothing goes through the CPU. Check what device-sharing API the pinned Burn version offers before planning around it.
- **Watching the Gaussians while they learn:** `igs encode --view[=MODE]` (e.g. `--view=ellipses`) opens this same viewer during the encode, starting in that mode. There is no second renderer: the viewer draws each parameter snapshot with the same projection, binning and `vis.rs` kernels as for a finished `.igs` file, so every mode and the `V` / `Space` toggle work live too. For runs without a window, `--vis-every N --vis-mode MODE --vis-dir out/` writes a PNG of that mode every N steps through `render --vis`, which can be turned into a video afterwards.
- Live encode: training runs on a worker thread. Every k steps (or every 100 ms) it sends a copy of the parameters to the viewer, which renders them itself. Training never waits for the window.
- Only re-render when something changes (camera, mode, new parameters).

---

## 6. File format `.igs` (little-endian)

```
magic "IGS1" | version u16 | flags u16 (quantized, has_index, zstd)
H u32 | W u32 | C u16 | N u32 | channel groups (u8 count + u8 per map)
bits: pos u8, scale u8, rot u8, feat u8
for each of xy, scale, rot, feat: min f32, max f32       (when quantized)
payload: bit-packed codes, attribute-major (all xy, then all scale, ...)
[optional] tile index: tile size u16, CSR offsets (u32), ids (ceil(log2 N) bits each)
```

Attribute-major layout + zstd compresses better than Gaussian-major. `igs info` prints paper bpp, file bpp and index bpp separately.

---

## 7. Testing (do this before any optimization)

1. **Oracles.** `raster/cpu.rs` (scalar, follows the CUDA code line by line) and `raster/dense.rs` (Burn tensor ops: compute α for every pixel×Gaussian, `topk`, gather, normalize, so Burn's autodiff gives the "true" gradient). Both run on images ≤ 64×64.
2. **Forward equality:** GPU vs CPU vs dense, max abs error ≤ 1e-5 on random scenes (proptest: random N, C ∈ {1,3,7,12}, sizes that are not multiples of 16, Gaussians that cross tiles and borders).
3. **Gradient checks:** CPU backward vs dense autodiff (≤ 1e-4 relative). Central finite differences in f64 on the CPU path for a few parameters. GPU backward vs CPU backward.
4. **Golden test vs reference:** export from Python one start state (`xy, scale, rot, feat`) + target image + the reference render + the reference grads after one step (a small script using `texbench`'s Image-GS install). Store as `.npy` under `tests/golden/`, read with `ndarray-npy`. igs must match the render and grads to 1e-4. This is the strongest parity test, because it removes RNG differences.
5. **Component tests:** SSIM vs `fused_ssim` numbers on the golden images. Sobel/gradient map vs scipy. Blur kernel vs torchvision. Bit packing round trip. LR schedule state machine (feed it a fake PSNR/SSIM sequence).
6. **End-to-end parity:** fit ≥10 images (e.g. the texbench set) at 3 rates with both implementations, then compare mean PSNR/SSIM (§1 criterion 1).

---

## 8. Milestones

Each milestone ends with something that runs and is tested.

| M | Content | Done when |
|---|---|---|
| **M0** | Cargo project, CLI skeleton (`encode`, `render`, `view`, `sample`, `info`, `bench`), image I/O, config with reference defaults, backend switch. | `igs info img.png` prints size, channels, bit depth. CI builds on Windows/Linux/macOS. |
| **M1** | Projection (§3.2) in tensor ops. CPU rasterizer forward + backward + binning (§3.3). Dense oracle. | Tests 7.1–7.3 pass on the CPU. |
| **M2** | `SplatBackend` + `Autodiff` wiring with the CPU kernels. Loss (L1 + SSIM), own Adam, fixed N, no growth. | Fits a 256² image on `--device cpu`, PSNR goes up steadily. |
| **M3** | Gradient start, progressive growth, LR schedule, early stop, eval logging, checkpoints. | Golden test (7.4) passes on the CPU. A full 512² fit finishes on CPU. |
| **M4** | CubeCL kernels: binning, forward, backward (CUDA atomics first, then wgpu with float atomics / CAS). | GPU forward and grads match the CPU (7.2/7.3). 2K fit runs on both GPU backends. |
| **M5** | STE quantization, `.igs` format, `render --height`, texture stacks, PSNR/SSIM report, bpp accounting. | Saving and loading gives a bit-identical render. Stack fit works for (3,3,1). |
| **M5b** | Viewer, first version: `igs view file.igs` with all six modes, `V`/`Space` toggle, zoom/pan, hover tooltip. `render --vis` for headless output. Readback path (§5.5). | Every mode renders a 2K file. Snapshot tests of `render --vis` on a small fixed scene pass. |
| **M6** | Parity run (7.6). Fix differences. | §1 criterion 1 met. |
| **M7** | Encoder speed: profile, subgroup reduction, buffer reuse, no host syncs inside a step, kernel fusion, coarse-to-fine, presets sweep, `--time-budget` / `--target-psnr`, `bench --encode`. | §1 criteria 3 and 4 met. |
| **M7b** | Live encode in the viewer (worker thread + snapshots). Shared wgpu device if the readback path misses 30 fps. | `igs view image.png` shows the encode as it runs without slowing it by more than 5%. §1 criterion 5 met. |
| **M8** | `sample` sampler + stored tile index + `bench` (random reads/s). | Sampler matches a full render at pixel positions. |

Suggested order of risk: M1 and M4 (correct and fast custom op) are the hard parts. Do M1 carefully: everything else depends on having a trusted oracle. Speed (M7) is a required goal, but tune it only after parity (M6), so every speed-up can be checked against a known-good `quality` result. The viewer (M5b) can start as soon as M4 renders on the GPU, and it helps debug M5–M7.

---

## 9. CLI sketch

```text
igs encode  <input.png|stack_dir|images_dir> -o out.igs [--bpp 0.5 | -n 10000]
            [--preset fast|balanced|quality] [--steps N] [--time-budget 5s] [--target-psnr 32]
            [--quantize --bits 16 | --pos-bits .. --scale-bits .. --rot-bits .. --feat-bits ..]
            [--config cfg.toml] [--seed 123] [--device wgpu|cuda|cpu]
            [--no-progressive] [--no-topk-norm] [--no-lr-schedule] [--parity|--pixel-center]
            [--view[=render|ellipses|ids|centers|topk|error]]
            [--vis-every N --vis-mode MODE --vis-dir out/] [--save-every N] [--log out/]
igs view    <out.igs | input.png> [--compare ref.png] [--mode render|ellipses|ids|centers|topk|error]
igs render  out.igs -o img.png [--height 4096] [--compare ref.png]
            [--vis ellipses|ids|centers|topk|error] [--contour 1|2|3] [--overlay 0.7]
igs sample  out.igs --uv points.bin -o colors.bin
igs info    out.igs | img.png
igs bench   out.igs [--render] [--random-reads 1e7] | --encode <images_dir>
```

`igs encode --view` is the same as `igs view input.png`: encode and watch it live, with the same renderer and toggle. `--view=ellipses` starts in the Gaussian outline view. `igs view` starts in the mode given by `--mode` (default `render`); `V` / `Space` switch from there.

`--no-topk-norm` (sum of all α·feat in the tile with no normalization) and `--no-inverse-scale` match the reference's ablation switches. They are cheap to support and help with checking the paper's ablations.

---

## 10. Risks and open questions

- **Burn API churn.** The custom-op / `Backward` / CubeCL launch APIs change between releases. Pin the version and keep all Burn-internal code in `raster/mod.rs` and `raster/cube.rs`.
- **Float atomics on wgpu** (§5.3): the biggest performance risk on non-NVIDIA GPUs. Measure the CAS fallback early (M4), before tuning anything else.
- **Host syncs:** reading `M` (intersection count) and eval metrics back to the CPU every step stalls the GPU. Keep eval at every 100 steps and use a growing buffer for `M`.
- **Dynamic shapes:** N changes 4 times. Burn handles that, but kernel caches are per shape. Make sure N is a runtime argument and not `comptime`.
- **RNG parity:** NumPy's `choice(p=…, replace=False)` cannot be matched bit for bit. That is why parity is measured with averages (§1) and the golden test fixes the start state.
- **Fast preset vs. quality:** the ≤ 10 s / ≤ 1 dB targets (§1 criterion 4) are guesses until M7 measures them. If the two can't both be met, keep the time target and report the dB gap, or make the time budget scale with image size.
- **Viewer and Burn on one GPU:** sharing a `wgpu::Device` between egui and Burn depends on what the pinned Burn version exposes. The readback path always works, so this only matters for frame rate.
- **Open:** f16 parameters / mixed precision? Not in v1. Keep f32 to match the reference.
- **Open:** should the default fix Q1 (half-pixel shift)? Decide after M6 shows the dB difference.

---

## 11. Hyperparameter table (reference `cfgs/default.yaml`)

| Key | Value | Key | Value |
|---|---|---|---|
| num_gaussians | 10000 | max_steps | 10000 |
| init_scale (px) | 5.0 | pos_lr | 5e-4 |
| topk | 10 | scale_lr | 2e-3 |
| tile (BLOCK_X/Y) | 16 | rot_lr | 2e-3 |
| EPS (tiled) | 1e-4 | feat_lr | 5e-3 |
| init_mode | gradient | eval_steps | 100 |
| init_random_ratio | 0.3 | decay_ratio | 10 |
| l1 / l2 / ssim weights | 1.0 / 0.0 / 0.1 | check_decay_steps | 1000 |
| gamma | 1.0 | max_decay_times | 1 |
| quantize | false | decay_threshold | 1e-3 (PSNR uses 100×) |
| pos/scale/rot/feat bits | 16 | initial_ratio | 0.5 |
| seed | 123 | add_steps / add_times | 500 / 4 |
| MAX_CHANNELS | 12 | post_min_steps | 3000 |
