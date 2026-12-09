//! Rendering/training backends. `gpu` runs CubeCL kernels on CUDA, HIP, Metal,
//! Vulkan, DX12 or WebGPU; `cpu` is a scalar + rayon version that follows the same
//! math line by line (and is the test oracle).

pub mod cpu;
pub mod gpu;
mod kernels;

use crate::gaussians::{Bits, Gaussians};
use crate::image_io::ImageF32;

/// Where output pixels sample the image.
///
/// Output pixel `(j, i)` evaluates the Gaussians at output coordinate `(j, i)`;
/// a Gaussian centered at image pixel coordinate `c = xy·(W, H)` sits at
/// `c·zoom − offset` in output coordinates, and its σ is multiplied by `zoom`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub width: u32,
    pub height: u32,
    pub zoom: [f32; 2],
    pub offset: [f32; 2],
}

impl View {
    /// The image at its own resolution.
    pub fn identity(w: u32, h: u32) -> Self {
        Self { width: w, height: h, zoom: [1.0, 1.0], offset: [0.0, 0.0] }
    }

    /// The whole image rendered at `out_w`×`out_h` (reference `render_height`).
    pub fn resized(img_w: u32, img_h: u32, out_w: u32, out_h: u32) -> Self {
        Self {
            width: out_w,
            height: out_h,
            zoom: [out_w as f32 / img_w as f32, out_h as f32 / img_h as f32],
            offset: [0.0, 0.0],
        }
    }

    /// The same view with the half-pixel fix (quirk Q1) applied when `pixel_center`.
    pub fn with_pixel_center(mut self, pixel_center: bool) -> Self {
        if pixel_center {
            self.offset[0] += 0.5;
            self.offset[1] += 0.5;
        }
        self
    }

    pub fn tiles(&self) -> (u32, u32) {
        (self.width.div_ceil(crate::gaussians::TILE), self.height.div_ceil(crate::gaussians::TILE))
    }
}

/// What the rasterizer writes besides the color image (one aux pair per pixel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aux {
    /// Nothing.
    None = 0,
    /// aux.0 = number of top-K slots with α > 1/255.
    TopK = 1,
    /// aux.0 = outline intensity in [0,1] at the chosen contour.
    Outline = 2,
    /// aux.0 = id of the nearest center (−1 if none), aux.1 = its distance in px.
    Centers = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOpts {
    pub aux: Aux,
    /// Contour in standard deviations for `Aux::Outline`.
    pub contour_sigma: f32,
    /// Outline half-width in output pixels.
    pub line_px: f32,
    /// Replace every Gaussian's color by a fixed color derived from its id.
    pub id_colors: bool,
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self { aux: Aux::None, contour_sigma: 1.0, line_px: 1.0, id_colors: false }
    }
}

pub struct RenderOut {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// HWC, unclamped.
    pub image: Vec<f32>,
    /// 2 floats per pixel, see [`Aux`]. Empty for `Aux::None`.
    pub aux: Vec<f32>,
}

/// One optimizer step's settings.
#[derive(Clone, Copy, Debug)]
pub struct StepParams {
    /// Learning rates for xy, scale, rot, feat.
    pub lr: [f32; 4],
    /// Index into the target pyramid (0 = full resolution, 1 = half).
    pub level: usize,
    pub l1: f32,
    pub l2: f32,
    pub ssim: f32,
    /// STE quantization bits, when training with `--quantize`.
    pub quantize: Option<Bits>,
    pub pixel_center: bool,
}

/// Gradients of the training loss w.r.t. the raw parameters (for tests).
#[derive(Clone, Debug, Default)]
pub struct Grads {
    pub xy: Vec<f32>,
    pub scale: Vec<f32>,
    pub rot: Vec<f32>,
    pub feat: Vec<f32>,
}

/// A device that can fit and render Gaussians. Keeps the parameters, Adam state and
/// target images resident; only `gaussians`, `render`, `eval` and `grads` read back.
pub trait Backend: Send {
    /// Human-readable device/runtime name.
    fn name(&self) -> String;
    /// Upload the target pyramid (level 0 = full resolution).
    fn set_targets(&mut self, levels: &[ImageF32]);
    /// Upload parameters and reset Adam (moments and step count).
    fn set_gaussians(&mut self, g: &Gaussians);
    /// Download parameters.
    fn gaussians(&mut self) -> Gaussians;
    /// One fused forward + loss + backward + Adam step. Does not wait for the device.
    fn step(&mut self, p: &StepParams);
    /// Render the current parameters through `view`.
    fn render(&mut self, view: &View, opts: &RenderOpts) -> RenderOut;
    /// PSNR and SSIM of the clamped render against level `level` of the target.
    fn eval(&mut self, level: usize, pixel_center: bool) -> (f64, f64);
    /// Forward + loss + backward without updating; returns the gradients.
    fn grads(&mut self, p: &StepParams) -> Grads;
    /// Wait for queued work.
    fn sync(&mut self);
    /// Per Gaussian, a count that is nonzero iff it was in some pixel's top-K in a
    /// training step since the previous call (or since `set_gaussians`); resets it.
    fn take_hits(&mut self) -> Vec<u32>;
    /// Overwrite Gaussians `idx[j]` with `new[j]` and clear their Adam moments;
    /// every other Gaussian keeps its optimizer state.
    fn relocate(&mut self, idx: &[usize], new: &Gaussians);
}

/// Copy Gaussian `j` of `src` over Gaussian `i` of `dst` (same channel count).
pub fn copy_gaussian(dst: &mut Gaussians, i: usize, src: &Gaussians, j: usize) {
    let c = dst.channels as usize;
    dst.xy[2 * i..2 * i + 2].copy_from_slice(&src.xy[2 * j..2 * j + 2]);
    dst.scale[2 * i..2 * i + 2].copy_from_slice(&src.scale[2 * j..2 * j + 2]);
    dst.rot[i] = src.rot[j];
    dst.feat[c * i..c * i + c].copy_from_slice(&src.feat[c * j..c * j + c]);
}

/// Zero the Adam moments of Gaussian `i` (arrays in xy, scale, rot, feat order).
pub fn clear_moments(m: &mut [Vec<f32>; 4], i: usize, c: usize) {
    m[0][2 * i..2 * i + 2].fill(0.0);
    m[1][2 * i..2 * i + 2].fill(0.0);
    m[2][i] = 0.0;
    m[3][c * i..c * i + c].fill(0.0);
}

/// Per-Gaussian projection shared by the CPU backend, the sampler and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Projected {
    /// Center in output pixels.
    pub xy: [f32; 2],
    /// Inverse covariance (a, b, c) of the upper triangle.
    pub conic: [f32; 3],
    /// Tile rectangle [min_x, min_y, max_x, max_y) (empty when not drawn).
    pub rect: [u32; 4],
}

/// §3.2: center, conic and tile rectangle of one Gaussian in `view`.
#[inline]
pub fn project_one(xy: [f32; 2], scale: [f32; 2], rot: f32, img_w: u32, img_h: u32, view: &View) -> Projected {
    let [zx, zy] = view.zoom;
    let cx = xy[0] * img_w as f32 * zx - view.offset[0];
    let cy = xy[1] * img_h as f32 * zy - view.offset[1];
    let (sn, cs) = rot.sin_cos();
    let d1 = scale[0] * scale[0];
    let d2 = scale[1] * scale[1];
    // conic = R diag(scale²) Rᵀ, then the view scaling.
    let ca = (cs * cs * d1 + sn * sn * d2) / (zx * zx);
    let cb = (cs * sn * (d1 - d2)) / (zx * zy);
    let cc = (sn * sn * d1 + cs * cs * d2) / (zy * zy);
    // Σ = R diag(σ²) Rᵀ with σ = 1/scale, scaled by zoom.
    let s1 = 1.0 / d1;
    let s2 = 1.0 / d2;
    let a = (cs * cs * s1 + sn * sn * s2) * zx * zx;
    let b = (cs * sn * (s1 - s2)) * zx * zy;
    let c = (sn * sn * s1 + cs * cs * s2) * zy * zy;
    let det = a * c - b * b;
    let mut p = Projected { xy: [cx, cy], conic: [ca, cb, cc], rect: [0; 4] };
    if det == 0.0 || !det.is_finite() || !ca.is_finite() || !cb.is_finite() || !cc.is_finite() || !cx.is_finite() || !cy.is_finite() {
        return p;
    }
    let mid = 0.5 * (a + c);
    let lambda = mid + (mid * mid - det).max(0.1).sqrt();
    let radius = (3.0 * lambda.sqrt()).ceil();
    if !(radius > 0.0) || !radius.is_finite() {
        return p;
    }
    let (tx, ty) = view.tiles();
    let t = crate::gaussians::TILE as f32;
    let clampt = |v: f32, n: u32| -> u32 { (v as i64).clamp(0, n as i64) as u32 };
    p.rect = [
        clampt((cx - radius) / t, tx),
        clampt((cy - radius) / t, ty),
        clampt((cx + radius + t - 1.0) / t, tx),
        clampt((cy + radius + t - 1.0) / t, ty),
    ];
    p
}

/// Gaussians covering each tile, in Gaussian order (CSR).
pub struct TileBins {
    pub offsets: Vec<u32>,
    pub ids: Vec<u32>,
}

pub fn bin_tiles(proj: &[Projected], view: &View) -> TileBins {
    let (tx, ty) = view.tiles();
    let nt = (tx * ty) as usize;
    let mut counts = vec![0u32; nt + 1];
    for p in proj {
        for y in p.rect[1]..p.rect[3] {
            for x in p.rect[0]..p.rect[2] {
                counts[(y * tx + x) as usize + 1] += 1;
            }
        }
    }
    for i in 1..=nt {
        counts[i] += counts[i - 1];
    }
    let mut cursor = counts.clone();
    let mut ids = vec![0u32; counts[nt] as usize];
    for (g, p) in proj.iter().enumerate() {
        for y in p.rect[1]..p.rect[3] {
            for x in p.rect[0]..p.rect[2] {
                let t = (y * tx + x) as usize;
                ids[cursor[t] as usize] = g as u32;
                cursor[t] += 1;
            }
        }
    }
    TileBins { offsets: counts, ids }
}

/// Top-K accumulator with the reference's replacement rule (fill empty slots, then
/// replace the minimum only when strictly greater).
#[derive(Clone, Copy)]
pub struct TopK {
    pub alpha: [f32; crate::gaussians::TOPK],
    pub id: [i32; crate::gaussians::TOPK],
    pub count: usize,
    min_i: usize,
}

impl Default for TopK {
    fn default() -> Self {
        Self { alpha: [0.0; crate::gaussians::TOPK], id: [-1; crate::gaussians::TOPK], count: 0, min_i: 0 }
    }
}

impl TopK {
    #[inline]
    pub fn insert(&mut self, a: f32, g: i32) {
        const K: usize = crate::gaussians::TOPK;
        if self.count < K {
            self.alpha[self.count] = a;
            self.id[self.count] = g;
            self.count += 1;
            if self.count == K {
                self.update_min();
            }
        } else if a > self.alpha[self.min_i] {
            self.alpha[self.min_i] = a;
            self.id[self.min_i] = g;
            self.update_min();
        }
    }

    #[inline]
    fn update_min(&mut self) {
        let mut mi = 0;
        for k in 1..crate::gaussians::TOPK {
            if self.alpha[k] < self.alpha[mi] {
                mi = k;
            }
        }
        self.min_i = mi;
    }
}

/// Gaussian exponent at offset `d = center − p`.
#[inline]
pub fn sigma_at(conic: [f32; 3], dx: f32, dy: f32) -> f32 {
    0.5 * (conic[0] * dx * dx + conic[2] * dy * dy) + conic[1] * dx * dy
}

/// Open the best backend for `choice` (see [`crate::device`]).
pub fn open(choice: crate::device::DeviceChoice) -> anyhow::Result<Box<dyn Backend>> {
    crate::device::open_backend(choice)
}
