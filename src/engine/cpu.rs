//! CPU backend: scalar + rayon, deterministic. The oracle for GPU tests.

use super::*;
use crate::gaussians::{EPS, TILE, TOPK, quantize_in_place};
use rayon::prelude::*;

pub struct CpuBackend {
    g: Gaussians,
    targets: Vec<ImageF32>,
    m: [Vec<f32>; 4],
    v: [Vec<f32>; 4],
    t: u32,
    hits: Vec<u32>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Forward result kept for the backward pass.
pub struct Forward {
    pub view: View,
    pub proj: Vec<Projected>,
    pub image: Vec<f32>,
    pub aux: Vec<f32>,
    pub topk: Vec<TopK>,
}

/// Render `g` through `view` (the reference forward pass, plus visualization aux).
pub fn forward(g: &Gaussians, view: &View, opts: &RenderOpts, keep_topk: bool) -> Forward {
    let c = g.channels as usize;
    let proj: Vec<Projected> = (0..g.len())
        .into_par_iter()
        .map(|i| {
            project_one([g.xy[2 * i], g.xy[2 * i + 1]], [g.scale[2 * i], g.scale[2 * i + 1]], g.rot[i], g.width, g.height, view)
        })
        .collect();
    let bins = bin_tiles(&proj, view);
    let (w, h) = (view.width as usize, view.height as usize);
    let (tx, _) = view.tiles();
    let aux_on = opts.aux != Aux::None;
    let contour_s = 0.5 * opts.contour_sigma * opts.contour_sigma;
    let mut image = vec![0f32; w * h * c];
    let mut aux = if aux_on { vec![0f32; w * h * 2] } else { Vec::new() };
    let mut topk = if keep_topk { vec![TopK::default(); w * h] } else { Vec::new() };

    let rows: Vec<(usize, &mut [f32])> = image.chunks_mut(w * c).enumerate().collect();
    let aux_rows: Vec<Option<&mut [f32]>> = if aux_on { aux.chunks_mut(w * 2).map(Some).collect() } else { (0..h).map(|_| None).collect() };
    let topk_rows: Vec<Option<&mut [TopK]>> = if keep_topk { topk.chunks_mut(w).map(Some).collect() } else { (0..h).map(|_| None).collect() };
    rows.into_par_iter().zip(aux_rows).zip(topk_rows).for_each(|(((y, row), mut arow), mut trow)| {
        for x in 0..w {
            let t = (y as u32 / TILE * tx + x as u32 / TILE) as usize;
            let (s0, s1) = (bins.offsets[t] as usize, bins.offsets[t + 1] as usize);
            let mut tk = TopK::default();
            let mut outline = 0f32;
            let mut best = (f32::INFINITY, -1i32);
            for &gid in &bins.ids[s0..s1] {
                let p = &proj[gid as usize];
                let dx = p.xy[0] - x as f32;
                let dy = p.xy[1] - y as f32;
                let s = sigma_at(p.conic, dx, dy);
                match opts.aux {
                    Aux::Outline => {
                        let gx = p.conic[0] * dx + p.conic[1] * dy;
                        let gy = p.conic[1] * dx + p.conic[2] * dy;
                        let gn = (gx * gx + gy * gy).sqrt().max(1e-6);
                        let d = (s - contour_s).abs() / gn;
                        outline = outline.max((1.0 - d / opts.line_px).clamp(0.0, 1.0));
                    }
                    Aux::Centers => {
                        let d2 = dx * dx + dy * dy;
                        if d2 < best.0 {
                            best = (d2, gid as i32);
                        }
                    }
                    _ => {}
                }
                if !(s >= 0.0) || !s.is_finite() {
                    continue;
                }
                tk.insert((-s).exp(), gid as i32);
            }
            let d: f32 = tk.alpha[..tk.count].iter().sum::<f32>() + EPS;
            for ch in 0..c {
                let mut acc = 0.0;
                for k in 0..tk.count {
                    acc += tk.alpha[k] / d * g.feat[tk.id[k] as usize * c + ch];
                }
                row[x * c + ch] = acc;
            }
            if let Some(a) = arow.as_deref_mut() {
                let (v0, v1) = match opts.aux {
                    Aux::TopK => (tk.alpha[..tk.count].iter().filter(|&&a| a > 1.0 / 255.0).count() as f32, 0.0),
                    Aux::Outline => (outline, 0.0),
                    Aux::Centers => (best.1 as f32, best.0.sqrt()),
                    Aux::None => (0.0, 0.0),
                };
                a[2 * x] = v0;
                a[2 * x + 1] = v1;
            }
            if let Some(tr) = trow.as_deref_mut() {
                tr[x] = tk;
            }
        }
    });
    Forward { view: *view, proj, image, aux, topk }
}

/// How much each Gaussian contributes to a render (see [`usage`]).
pub struct Usage {
    /// Σ over pixels of the Gaussian's normalized weight α/(Σα + ε) in that pixel's
    /// top-K (in pixel units: 1.0 = one pixel's worth of color).
    pub weight: Vec<f32>,
    /// Pixels whose top-K contains the Gaussian.
    pub hits: Vec<u32>,
    /// Tile-list entries, and entries that are in no pixel's top-K in their tile.
    pub entries: usize,
    pub unused_entries: usize,
    /// Entries whose 3σ ellipse (exponent ≤ 4.5) misses every pixel of the tile.
    pub outside_3sigma: usize,
}

/// Per-Gaussian contribution to the render through `view`.
pub fn usage(g: &Gaussians, view: &View) -> Usage {
    let f = forward(g, view, &RenderOpts::default(), true);
    let bins = bin_tiles(&f.proj, view);
    let (w, h) = (view.width as usize, view.height as usize);
    let (tx, ty) = view.tiles();
    let mut weight = vec![0f32; g.len()];
    let mut hits = vec![0u32; g.len()];
    let mut unused_entries = 0;
    let mut outside_3sigma = 0;
    for t in 0..(tx * ty) as usize {
        let (bx, by) = ((t % tx as usize) * TILE as usize, (t / tx as usize) * TILE as usize);
        let mut used = std::collections::HashSet::new();
        for y in by..(by + TILE as usize).min(h) {
            for x in bx..(bx + TILE as usize).min(w) {
                let tk = &f.topk[y * w + x];
                let d: f32 = tk.alpha[..tk.count].iter().sum::<f32>() + EPS;
                for k in 0..tk.count {
                    let id = tk.id[k] as usize;
                    weight[id] += tk.alpha[k] / d;
                    hits[id] += 1;
                    used.insert(id as u32);
                }
            }
        }
        let list = &bins.ids[bins.offsets[t] as usize..bins.offsets[t + 1] as usize];
        unused_entries += list.iter().filter(|id| !used.contains(id)).count();
        for &id in list {
            let p = &f.proj[id as usize];
            let near = (by..(by + TILE as usize).min(h)).any(|y| (bx..(bx + TILE as usize).min(w)).any(|x| sigma_at(p.conic, p.xy[0] - x as f32, p.xy[1] - y as f32) <= 4.5));
            if !near {
                outside_3sigma += 1;
            }
        }
    }
    Usage { weight, hits, entries: bins.ids.len(), unused_entries, outside_3sigma }
}

/// Raster backward: grads w.r.t. projected centers (2N), conics (3N) and features (CN).
pub fn raster_backward(g: &Gaussians, fwd: &Forward, v_out: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = g.len();
    let c = g.channels as usize;
    let w = fwd.view.width as usize;
    let zero = || (vec![0f32; 2 * n], vec![0f32; 3 * n], vec![0f32; c * n]);
    fwd.topk
        .par_chunks(w)
        .enumerate()
        .fold(zero, |mut acc, (y, row)| {
            for (x, tk) in row.iter().enumerate() {
                if tk.count == 0 {
                    continue;
                }
                let pix = y * w + x;
                let vo = &v_out[pix * c..(pix + 1) * c];
                let d: f32 = tk.alpha[..tk.count].iter().sum::<f32>() + EPS;
                let mut vn = [0f32; TOPK];
                let mut s_sum = 0f32;
                for k in 0..tk.count {
                    let gi = tk.id[k] as usize;
                    vn[k] = (0..c).map(|ch| g.feat[gi * c + ch] * vo[ch]).sum();
                    s_sum += tk.alpha[k] * vn[k];
                }
                for k in 0..tk.count {
                    let gi = tk.id[k] as usize;
                    let a = tk.alpha[k];
                    for ch in 0..c {
                        acc.2[gi * c + ch] += a / d * vo[ch];
                    }
                    let v_alpha = vn[k] / d - s_sum / (d * d);
                    let vs = -a * v_alpha;
                    let p = &fwd.proj[gi];
                    let dx = p.xy[0] - x as f32;
                    let dy = p.xy[1] - y as f32;
                    acc.1[3 * gi] += vs * 0.5 * dx * dx;
                    acc.1[3 * gi + 1] += vs * dx * dy;
                    acc.1[3 * gi + 2] += vs * 0.5 * dy * dy;
                    acc.0[2 * gi] += vs * (p.conic[0] * dx + p.conic[1] * dy);
                    acc.0[2 * gi + 1] += vs * (p.conic[1] * dx + p.conic[2] * dy);
                }
            }
            acc
        })
        .reduce(zero, |mut a, b| {
            a.0.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
            a.1.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
            a.2.iter_mut().zip(&b.2).for_each(|(x, y)| *x += y);
            a
        })
}

/// Projection backward: (v_center, v_conic) → (v_xy, v_scale, v_rot).
pub fn project_backward(g: &Gaussians, view: &View, v_c: &[f32], v_con: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = g.len();
    let [zx, zy] = view.zoom;
    let mut gxy = vec![0f32; 2 * n];
    let mut gs = vec![0f32; 2 * n];
    let mut gr = vec![0f32; n];
    for i in 0..n {
        gxy[2 * i] = v_c[2 * i] * g.width as f32 * zx;
        gxy[2 * i + 1] = v_c[2 * i + 1] * g.height as f32 * zy;
        let va = v_con[3 * i] / (zx * zx);
        let vb = v_con[3 * i + 1] / (zx * zy);
        let vc = v_con[3 * i + 2] / (zy * zy);
        let (sn, cs) = g.rot[i].sin_cos();
        let (sx, sy) = (g.scale[2 * i], g.scale[2 * i + 1]);
        let (d1, d2) = (sx * sx, sy * sy);
        let g_d1 = va * cs * cs + vb * cs * sn + vc * sn * sn;
        let g_d2 = va * sn * sn - vb * cs * sn + vc * cs * cs;
        gs[2 * i] = g_d1 * 2.0 * sx;
        gs[2 * i + 1] = g_d2 * 2.0 * sy;
        gr[i] = (d1 - d2) * (-2.0 * cs * sn * va + (cs * cs - sn * sn) * vb + 2.0 * cs * sn * vc);
    }
    (gxy, gs, gr)
}

impl CpuBackend {
    pub fn new() -> Self {
        Self { g: Gaussians::default(), targets: Vec::new(), m: Default::default(), v: Default::default(), t: 0, hits: Vec::new() }
    }

    fn train_view(&self, level: usize, pixel_center: bool) -> View {
        let t = &self.targets[level];
        View::resized(self.g.width, self.g.height, t.width, t.height).with_pixel_center(pixel_center)
    }

    fn effective(&self, p: &StepParams) -> Gaussians {
        let mut g = self.g.clone();
        if let Some(b) = p.quantize {
            quantize_in_place(&mut g.xy, b.pos);
            quantize_in_place(&mut g.scale, b.scale);
            quantize_in_place(&mut g.rot, b.rot);
            quantize_in_place(&mut g.feat, b.feat);
        }
        g
    }

    /// Loss value and gradients at the current parameters.
    pub fn loss_and_grads(&self, p: &StepParams) -> (f64, Grads) {
        let (loss, g, _) = self.loss_grads_topk(p);
        (loss, g)
    }

    fn loss_grads_topk(&self, p: &StepParams) -> (f64, Grads, Vec<TopK>) {
        let ge = self.effective(p);
        let view = self.train_view(p.level, p.pixel_center);
        let fwd = forward(&ge, &view, &RenderOpts::default(), true);
        let t = &self.targets[p.level];
        let (loss, v_img) = crate::metrics::loss_and_grad(&fwd.image, &t.data, t.width as usize, t.height as usize, t.channels as usize, p.l1, p.l2, p.ssim);
        let (v_c, v_con, v_feat) = raster_backward(&ge, &fwd, &v_img);
        let (gxy, gs, gr) = project_backward(&ge, &view, &v_c, &v_con);
        (loss, Grads { xy: gxy, scale: gs, rot: gr, feat: v_feat }, fwd.topk)
    }
}

fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, t: u32) {
    const B1: f32 = 0.9;
    const B2: f32 = 0.999;
    const E: f32 = 1e-8;
    let bc1 = 1.0 - B1.powi(t as i32);
    let bc2 = 1.0 - B2.powi(t as i32);
    for i in 0..p.len() {
        m[i] = B1 * m[i] + (1.0 - B1) * g[i];
        v[i] = B2 * v[i] + (1.0 - B2) * g[i] * g[i];
        p[i] -= lr / bc1 * m[i] / ((v[i] / bc2).sqrt() + E);
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("cpu ({} threads)", rayon::current_num_threads())
    }

    fn set_targets(&mut self, levels: &[ImageF32]) {
        self.targets = levels.to_vec();
    }

    fn set_gaussians(&mut self, g: &Gaussians) {
        self.g = g.clone();
        let sizes = [g.xy.len(), g.scale.len(), g.rot.len(), g.feat.len()];
        self.m = sizes.map(|s| vec![0.0; s]);
        self.v = sizes.map(|s| vec![0.0; s]);
        self.t = 0;
        self.hits = vec![0; g.len()];
    }

    fn gaussians(&mut self) -> Gaussians {
        self.g.clone()
    }

    fn step(&mut self, p: &StepParams) {
        let (_, gr, topk) = self.loss_grads_topk(p);
        for tk in &topk {
            for &id in &tk.id[..tk.count] {
                self.hits[id as usize] += 1;
            }
        }
        self.t += 1;
        let t = self.t;
        let [m0, m1, m2, m3] = &mut self.m;
        let [v0, v1, v2, v3] = &mut self.v;
        adam(&mut self.g.xy, &gr.xy, m0, v0, p.lr[0], t);
        adam(&mut self.g.scale, &gr.scale, m1, v1, p.lr[1], t);
        adam(&mut self.g.rot, &gr.rot, m2, v2, p.lr[2], t);
        adam(&mut self.g.feat, &gr.feat, m3, v3, p.lr[3], t);
    }

    fn render(&mut self, view: &View, opts: &RenderOpts) -> RenderOut {
        let g = if opts.id_colors { self.g.with_id_colors() } else { self.g.clone() };
        let f = forward(&g, view, opts, false);
        RenderOut { width: view.width, height: view.height, channels: g.channels, image: f.image, aux: f.aux }
    }

    fn eval(&mut self, level: usize, pixel_center: bool) -> (f64, f64) {
        let view = self.train_view(level, pixel_center);
        let f = forward(&self.g, &view, &RenderOpts::default(), false);
        let img: Vec<f32> = f.image.iter().map(|v| v.clamp(0.0, 1.0)).collect();
        let t = &self.targets[level];
        let psnr = crate::metrics::psnr(&img, &t.data);
        let (ssim, _) = crate::metrics::ssim(&img, &t.data, t.width as usize, t.height as usize, t.channels as usize, false);
        (psnr, ssim)
    }

    fn grads(&mut self, p: &StepParams) -> Grads {
        self.loss_and_grads(p).1
    }

    fn take_hits(&mut self) -> Vec<u32> {
        let n = self.g.len();
        std::mem::replace(&mut self.hits, vec![0; n])
    }

    fn relocate(&mut self, idx: &[usize], new: &Gaussians) {
        let c = self.g.channels as usize;
        for (j, &i) in idx.iter().enumerate() {
            copy_gaussian(&mut self.g, i, new, j);
            clear_moments(&mut self.m, i, c);
            clear_moments(&mut self.v, i, c);
        }
    }

    fn sync(&mut self) {}
}
