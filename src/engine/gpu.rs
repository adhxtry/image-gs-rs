//! GPU backend on CubeCL. One implementation serves every runtime; the only
//! per-runtime choice is native f32 atomics vs. a compare-exchange loop.

use super::kernels as k;
use super::*;
use crate::gaussians::TOPK;
// Packed top-K storage puts two slots in each word.
const _: () = assert!(TOPK % 2 == 0);
use cubecl::client::Client;
use cubecl::ir::features::{AtomicUsage, Plane};
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Cube grid for `n` units in 256-unit cubes (2D, so large launches stay in limits).
fn grid(n: usize) -> CubeCount {
    let cubes = n.div_ceil(k::BLOCK as usize).max(1);
    let x = cubes.min(32768);
    let y = cubes.div_ceil(x);
    CubeCount::Static(x as u32, y as u32, 1)
}

fn grid_cubes(n: usize) -> usize {
    match grid(n) {
        CubeCount::Static(x, y, z) => (x * y * z) as usize,
        _ => unreachable!(),
    }
}

fn dim() -> CubeDim {
    CubeDim::new_1d(k::BLOCK)
}

fn arg(h: &Handle, len: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(h.clone(), len.max(1)) }
}

/// HWC → one plane per channel (the layout of training renders on the GPU).
fn planar(t: &ImageF32) -> Vec<f32> {
    let c = t.channels as usize;
    let npix = (t.width * t.height) as usize;
    let mut out = vec![0f32; npix * c];
    for (p, px) in t.data.chunks_exact(c).enumerate() {
        for (ch, &v) in px.iter().enumerate() {
            out[ch * npix + p] = v;
        }
    }
    out
}

/// A target image, stored planar.
struct Target {
    img: Handle,
    w: u32,
    h: u32,
    c: u32,
}

struct Params {
    n: usize,
    c: usize,
    w: u32,
    h: u32,
    t: [Handle; 4],
    m: [Handle; 4],
    v: [Handle; 4],
    step: u32,
    id_colors: Option<Handle>,
    /// Per-Gaussian top-K appearance counts since the last `take_hits`.
    hits: Handle,
}

impl Params {
    fn lens(&self) -> [usize; 4] {
        [2 * self.n, 2 * self.n, self.n, self.n * self.c]
    }
}

struct Binned {
    pxy: Handle,
    conic: Handle,
    offsets: Handle,
    ids: Handle,
    cap: u32,
    tiles: (u32, u32),
}

pub struct GpuBackend {
    client: Client,
    label: String,
    native_atomics: bool,
    /// Subgroup (plane) operations, used to reduce gradients before the atomics.
    plane_ops: bool,
    /// Fixed plane width for the reduce-scatter backward (0 = use plane sums).
    plane_width: u32,
    /// Stage tile lists through shared memory (all runtimes except FXC/DX12).
    staged: bool,
    win: Handle,
    targets: Vec<Target>,
    p: Option<Params>,
    /// Tile-list capacity (entries) and how many steps since `total` was checked.
    cap: u32,
    since_check: u32,
    last_key: (usize, u32, u32),
    /// `IGS_PROFILE=1`: sync after every phase and accumulate wall time per phase.
    prof: Option<std::cell::RefCell<(std::time::Instant, Vec<(&'static str, f64, u32)>)>>,
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        if let Some(p) = &self.prof {
            let p = p.borrow();
            let total: f64 = p.1.iter().map(|e| e.1).sum();
            eprintln!("GPU phase times ({}):", self.label);
            for (name, t, calls) in &p.1 {
                eprintln!("  {name:<14} {:>9.1} ms  {:>5.1}%  {calls} calls  {:.3} ms/call", t * 1e3, 100.0 * t / total.max(1e-12), t * 1e3 / *calls as f64);
            }
        }
    }
}

impl GpuBackend {
    /// Create the backend and run a probe kernel. Panics if the runtime cannot
    /// compile or run code (callers wrap this in `catch_unwind`).
    pub fn new(device: &cubecl::Device, label: String) -> Self {
        let client = device.client();
        let ty = cubecl::ir::Type::atomic(f32::elem_type_native());
        let native_atomics = client.properties().atomic_type_usage(ty).contains(AtomicUsage::Add);
        let plane_ops = client.features().plane.contains(Plane::Ops) && std::env::var_os("IGS_NO_PLANE").is_none();
        let hw = &client.properties().hardware;
        let fixed = hw.plane_size_min == hw.plane_size_max && hw.plane_size_min.is_power_of_two();
        // The reduce-scatter needs the padded field count (c + 5 ≤ 17 → 32) to fit in
        // one plane of fixed width. Only width 32 (NVIDIA, Apple, RDNA in wave32 mode)
        // has been run; other widths use plain plane sums.
        let plane_width = if plane_ops && fixed && hw.plane_size_min == 32 && std::env::var_os("IGS_NO_RS").is_none() { 32 } else { 0 };
        let out = client.empty(64 * 4);
        k::probe::launch(&client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(64), arg(&out, 64));
        let bytes = client.read_one(out).expect("probe kernel failed");
        let v = f32::from_bytes(&bytes);
        assert!((v[3] - 4.0).abs() < 1e-3, "probe kernel produced wrong values");
        let win = client.create_from_slice(f32::as_bytes(&crate::metrics::ssim_window()));
        let staged = !client.name().contains("wgsl");
        let reduce = match (plane_ops, plane_width) {
            (false, _) => ", no subgroups",
            (true, 0) => ", subgroup sums",
            _ => "",
        };
        let label = format!("{label} [{}{}{reduce}]", client.name(), if native_atomics { "" } else { ", CAS atomics" });
        let mut b = Self { client, label, native_atomics, plane_ops, plane_width, staged, win, targets: Vec::new(), p: None, cap: 0, since_check: u32::MAX, last_key: (0, 0, 0), prof: None };
        b.self_test();
        if std::env::var_os("IGS_PROFILE").is_some() {
            b.prof = Some(std::cell::RefCell::new((std::time::Instant::now(), Vec::new())));
        }
        b
    }

    /// Compile and run every kernel once on a tiny scene and compare with the CPU
    /// backend, so a runtime that cannot build or run them is rejected when the
    /// device is chosen rather than in the middle of an encode.
    fn self_test(&mut self) {
        let (w, h, c) = (20u32, 18u32, 3u32);
        let mut g = Gaussians::new(w, h, c);
        for i in 0..12 {
            let f = i as f32 / 12.0;
            g.push([0.1 + 0.8 * f, 0.9 - 0.7 * f], [0.3, 0.2 + 0.1 * f], f * 2.0, &[f, 1.0 - f, 0.5]);
        }
        let data: Vec<f32> = (0..w * h * c).map(|i| (i % 7) as f32 / 7.0).collect();
        let img = ImageF32::new(w, h, c, data);
        self.set_targets(std::slice::from_ref(&img));
        self.set_gaussians(&g);
        let view = View::identity(w, h);
        let mut cpu = super::cpu::CpuBackend::new();
        cpu.set_targets(&[img]);
        cpu.set_gaussians(&g);
        for aux in [Aux::None, Aux::TopK, Aux::Outline, Aux::Centers] {
            let o = RenderOpts { aux, ..Default::default() };
            let a = self.render(&view, &o).image;
            let b = cpu.render(&view, &o).image;
            let err = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(err < 1e-3, "self-test render mismatch ({err})");
        }
        let sp = StepParams { lr: [1e-3; 4], level: 0, l1: 1.0, l2: 0.0, ssim: 0.1, quantize: Some(Bits::uniform(12)), pixel_center: false };
        let ga = self.grads(&sp);
        let gb = cpu.grads(&sp);
        let scale = gb.feat.iter().map(|v| v.abs()).fold(1e-9f32, f32::max);
        let err = ga.feat.iter().zip(&gb.feat).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(err < 1e-2 * scale, "self-test gradient mismatch ({err} vs {scale})");
        self.step(&StepParams { quantize: None, ..sp });
        let (psnr, _) = self.eval(0, false);
        assert!(psnr.is_finite(), "self-test eval failed");
        self.p = None;
        self.targets.clear();
        self.cap = 0;
        self.since_check = u32::MAX;
    }

    /// Charge the time since the previous mark to `name` (profiling only).
    fn mark(&self, name: &'static str) {
        if let Some(p) = &self.prof {
            let _ = cubecl::future::block_on(self.client.sync());
            let mut p = p.borrow_mut();
            let dt = p.0.elapsed().as_secs_f64();
            match p.1.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += dt;
                    e.2 += 1;
                }
                None => p.1.push((name, dt, 1)),
            }
            p.0 = std::time::Instant::now();
        }
    }

    fn upload(&self, v: &[f32]) -> Handle {
        if v.is_empty() {
            return self.client.create_from_slice(f32::as_bytes(&[0.0]));
        }
        self.client.create_from_slice(f32::as_bytes(v))
    }

    fn download(&self, h: &Handle, len: usize) -> Vec<f32> {
        if len == 0 {
            return Vec::new();
        }
        let b = self.client.read_one_unchecked(h.clone());
        f32::from_bytes(&b)[..len].to_vec()
    }

    fn zeros_f32(&self, n: usize) -> Handle {
        let h = self.client.empty(n.max(1) * 4);
        k::fill_f32::launch(&self.client, grid(n), dim(), arg(&h, n), 0.0f32, n as u32);
        h
    }

    fn zeros_u32(&self, n: usize) -> Handle {
        let h = self.client.empty(n.max(1) * 4);
        k::fill_u32::launch(&self.client, grid(n), dim(), arg(&h, n), 0u32, n as u32);
        h
    }

    fn params(&self) -> &Params {
        self.p.as_ref().expect("set_gaussians was not called")
    }

    fn train_view(&self, level: usize, pixel_center: bool) -> View {
        let p = self.params();
        let t = &self.targets[level];
        View::resized(p.w, p.h, t.w, t.h).with_pixel_center(pixel_center)
    }

    /// STE-quantized copies of the parameters (or the parameters themselves).
    fn effective(&self, quant: Option<Bits>) -> [Handle; 4] {
        let p = self.params();
        let Some(bits) = quant else {
            return p.t.clone();
        };
        let bs = [bits.pos, bits.scale, bits.rot, bits.feat];
        let lens = p.lens();
        std::array::from_fn(|i| {
            if bs[i] >= 32 {
                return p.t[i].clone();
            }
            let n = lens[i];
            let mm = self.client.empty(8);
            k::min_max::launch(&self.client, CubeCount::Static(1, 1, 1), dim(), arg(&p.t[i], n), arg(&mm, 2), n as u32);
            let out = self.client.empty(n.max(1) * 4);
            let levels = ((1u64 << bs[i]) - 1) as f32;
            k::quantize::launch(&self.client, grid(n), dim(), arg(&p.t[i], n), arg(&mm, 2), arg(&out, n), n as u32, levels);
            out
        })
    }

    /// Projection, tile counting, scan and scatter.
    fn bin(&mut self, eff: &[Handle; 4], view: &View, exact: bool) -> Binned {
        let (n, w, h) = {
            let p = self.params();
            (p.n, p.w, p.h)
        };
        let (tx, ty) = view.tiles();
        let nt = (tx * ty) as usize;
        let pxy = self.client.empty(2 * n.max(1) * 4);
        let conic = self.client.empty(3 * n.max(1) * 4);
        let rect = self.client.empty(4 * n.max(1) * 4);
        let count = self.zeros_u32(nt);
        k::project::launch(
            &self.client,
            grid(n),
            dim(),
            arg(&eff[0], 2 * n),
            arg(&eff[1], 2 * n),
            arg(&eff[2], n),
            arg(&pxy, 2 * n),
            arg(&conic, 3 * n),
            arg(&rect, 4 * n),
            arg(&count, nt),
            n as u32,
            w as f32,
            h as f32,
            view.zoom[0],
            view.zoom[1],
            view.offset[0],
            view.offset[1],
            tx,
            ty,
        );
        let offsets = self.client.empty((nt + 1) * 4);
        let cursor = self.client.empty(nt.max(1) * 4);
        let total = self.client.empty(4);
        k::scan_tiles::launch(&self.client, CubeCount::Static(1, 1, 1), dim(), arg(&count, nt), arg(&offsets, nt + 1), arg(&cursor, nt), arg(&total, 1), nt as u32);

        // Size the id list. Reading the total back stalls the queue, so the training
        // loop only checks it every few steps (and on any change of N or level).
        let key = (n, view.width, view.height);
        if exact || key != self.last_key || self.since_check >= 8 || self.cap == 0 {
            let b = self.client.read_one_unchecked(total.clone());
            let m = u32::from_bytes(&b)[0];
            if self.prof.is_some() && std::env::var_os("IGS_PROFILE_BINS").is_some() { eprintln!("bins: {} entries / {} tiles = {:.1} per tile ({}x{})", m, nt, m as f64 / nt as f64, view.width, view.height); }
            if exact {
                // Never shrink the training buffer for a one-off render.
                if m > self.cap {
                    self.cap = m;
                }
            } else if m > self.cap * 9 / 10 || self.cap > 4 * m.max(1 << 16) {
                self.cap = (m as f64 * 1.3) as u32 + 1024;
            }
            self.since_check = 0;
            self.last_key = key;
        } else {
            self.since_check += 1;
        }
        let cap = self.cap.max(1);
        let ids = self.client.empty(cap as usize * 4);
        k::scatter_ids::launch(&self.client, grid(n), dim(), arg(&rect, 4 * n), arg(&cursor, nt), arg(&ids, cap as usize), n as u32, tx, cap);
        Binned { pxy, conic, offsets, ids, cap, tiles: (tx, ty) }
    }

    /// Whether top-K list positions need 32 bits (a tile list can hold at most N
    /// entries; 0xFFFF marks an empty slot in the packed 16-bit form).
    fn wide_topk(n: usize) -> bool {
        n >= 65535 || std::env::var_os("IGS_WIDE_TOPK").is_some()
    }

    /// Rasterize; returns (image, topk, aux).
    /// `planar`: one image plane per channel (training/eval) instead of HWC.
    fn raster(&self, b: &Binned, feat: &Handle, c: usize, view: &View, opts: &RenderOpts, store_topk: bool, planar: bool) -> (Handle, Handle, Handle) {
        let npix = (view.width * view.height) as usize;
        let img = self.client.empty((npix * c).max(1) * 4);
        let wide = Self::wide_topk(self.params().n);
        let tk = if wide { TOPK } else { TOPK / 2 };
        let topk = if store_topk { self.client.empty((npix * tk).max(1) * 4) } else { self.client.empty(4) };
        let aux_on = opts.aux != Aux::None;
        let aux = if aux_on { self.client.empty((npix * 2).max(1) * 4) } else { self.client.empty(4) };
        let n = self.params().n;
        k::rasterize::launch(
            &self.client,
            CubeCount::Static(b.tiles.0, b.tiles.1, 1),
            CubeDim::new_2d(k::TILE, k::TILE),
            arg(&b.offsets, (b.tiles.0 * b.tiles.1) as usize + 1),
            arg(&b.ids, b.cap as usize),
            arg(&b.pxy, 2 * n),
            arg(&b.conic, 3 * n),
            arg(feat, n * c),
            arg(&img, npix * c),
            arg(&topk, if store_topk { npix * tk } else { 1 }),
            arg(&aux, if aux_on { npix * 2 } else { 1 }),
            view.width,
            view.height,
            b.cap,
            0.5 * opts.contour_sigma * opts.contour_sigma,
            opts.line_px,
            c,
            TOPK,
            opts.aux as u32,
            store_topk,
            wide,
            planar,
            self.staged,
        );
        (img, topk, aux)
    }

    /// SSIM against target `t`: with `grad`, the three derivative maps of
    /// `scale · S`; otherwise `[ssim map, -, -]`.
    fn ssim_pass(&self, img: &Handle, t: &Target, scale: f32, grad: bool, clamp: bool) -> [Handle; 3] {
        let c = t.c as usize;
        let total = (t.w * t.h) as usize * c;
        let o: [Handle; 3] = std::array::from_fn(|i| if i == 0 || grad { self.client.empty(total * 4) } else { self.client.empty(4) });
        let ol = if grad { total } else { 1 };
        let (gx, gy, gz) = k::strip_grid(t.w, t.h, t.c);
        k::ssim_strip::launch(
            &self.client,
            CubeCount::Static(gx, gy, gz),
            CubeDim::new_1d(256),
            arg(img, total),
            arg(&t.img, total),
            arg(&self.win, 11),
            arg(&o[0], total),
            arg(&o[1], ol),
            arg(&o[2], ol),
            t.w,
            t.h,
            scale,
            grad,
            clamp,
        );
        o
    }

    /// Forward + loss + backward. Returns the raw-parameter gradients (device).
    fn forward_backward(&mut self, sp: &StepParams) -> [Handle; 4] {
        self.mark("other");
        let eff = self.effective(sp.quantize);
        self.mark("quantize");
        let view = self.train_view(sp.level, sp.pixel_center);
        let (n, c, pw, ph) = {
            let p = self.params();
            (p.n, p.c, p.w, p.h)
        };
        let b = self.bin(&eff, &view, false);
        self.mark("bin");
        let (img, topk, _) = self.raster(&b, &eff[3], c, &view, &RenderOpts::default(), true, true);
        self.mark("raster");

        let t = &self.targets[sp.level];
        let total = (t.w * t.h) as usize * c;
        let v_img = self.client.empty(total * 4);
        let use_ssim = sp.ssim != 0.0;
        let d = if use_ssim { Some(self.ssim_pass(&img, t, -sp.ssim / total as f32, true, false)) } else { None };
        self.mark("ssim_fwd");
        match &d {
            Some([da, db, dc]) => {
                let (gx, gy, gz) = k::strip_grid(t.w, t.h, t.c);
                k::loss_grad_strip::launch(
                    &self.client,
                    CubeCount::Static(gx, gy, gz),
                    CubeDim::new_1d(256),
                    arg(da, total),
                    arg(db, total),
                    arg(dc, total),
                    arg(&self.win, 11),
                    arg(&img, total),
                    arg(&t.img, total),
                    arg(&v_img, total),
                    t.w,
                    t.h,
                    sp.l1,
                    sp.l2,
                    1.0 / total as f32,
                );
            }
            None => {
                k::loss_grad_plain::launch(&self.client, grid(total), dim(), arg(&img, total), arg(&t.img, total), arg(&v_img, total), total as u32, sp.l1, sp.l2, 1.0 / total as f32);
            }
        }

        self.mark("loss+ssim");
        let v_xy = self.zeros_f32(2 * n);
        let v_con = self.zeros_f32(3 * n);
        let v_feat = self.zeros_f32(c * n);
        let npix = (view.width * view.height) as usize;
        let wide = Self::wide_topk(n);
        macro_rules! bwd {
            ($m:ident) => {
                k::$m::raster_backward::launch(
                    &self.client,
                    CubeCount::Static(b.tiles.0, b.tiles.1, 1),
                    CubeDim::new_2d(k::TILE, k::TILE),
                    arg(&b.offsets, (b.tiles.0 * b.tiles.1) as usize + 1),
                    arg(&b.ids, b.cap as usize),
                    arg(&topk, npix * if wide { TOPK } else { TOPK / 2 }),
                    arg(&b.pxy, 2 * n),
                    arg(&b.conic, 3 * n),
                    arg(&eff[3], n * c),
                    arg(&v_img, total),
                    arg(&v_xy, 2 * n),
                    arg(&v_con, 3 * n),
                    arg(&v_feat, c * n),
                    arg(&self.params().hits, n),
                    view.width,
                    view.height,
                    c,
                    TOPK,
                    self.plane_ops,
                    self.plane_width,
                    wide,
                )
            };
        }
        if self.native_atomics {
            bwd!(bwd_native);
        } else {
            bwd!(bwd_cas);
        }
        self.mark("raster_bwd");
        let g_xy = self.client.empty(2 * n.max(1) * 4);
        let g_s = self.client.empty(2 * n.max(1) * 4);
        let g_r = self.client.empty(n.max(1) * 4);
        k::project_backward::launch(
            &self.client,
            grid(n),
            dim(),
            arg(&eff[1], 2 * n),
            arg(&eff[2], n),
            arg(&v_xy, 2 * n),
            arg(&v_con, 3 * n),
            arg(&g_xy, 2 * n),
            arg(&g_s, 2 * n),
            arg(&g_r, n),
            n as u32,
            pw as f32,
            ph as f32,
            view.zoom[0],
            view.zoom[1],
        );
        self.mark("project_bwd");
        [g_xy, g_s, g_r, v_feat]
    }
}

impl Backend for GpuBackend {
    fn name(&self) -> String {
        self.label.clone()
    }

    fn set_targets(&mut self, levels: &[ImageF32]) {
        self.targets = levels
            .iter()
            .map(|t| Target { img: self.upload(&planar(t)), w: t.width, h: t.height, c: t.channels })
            .collect();
    }

    fn set_gaussians(&mut self, g: &Gaussians) {
        let n = g.len();
        let c = g.channels as usize;
        let t = [self.upload(&g.xy), self.upload(&g.scale), self.upload(&g.rot), self.upload(&g.feat)];
        let lens = [2 * n, 2 * n, n, n * c];
        let m = lens.map(|l| self.zeros_f32(l));
        let v = lens.map(|l| self.zeros_f32(l));
        let hits = self.zeros_u32(n);
        self.p = Some(Params { n, c, w: g.width, h: g.height, t, m, v, step: 0, id_colors: None, hits });
        self.since_check = u32::MAX;
    }

    fn gaussians(&mut self) -> Gaussians {
        let p = self.params();
        let lens = p.lens();
        let mut g = Gaussians::new(p.w, p.h, p.c as u32);
        g.xy = self.download(&p.t[0], lens[0]);
        g.scale = self.download(&p.t[1], lens[1]);
        g.rot = self.download(&p.t[2], lens[2]);
        g.feat = self.download(&p.t[3], lens[3]);
        g
    }

    fn step(&mut self, sp: &StepParams) {
        if self.params().n == 0 {
            return;
        }
        let grads = self.forward_backward(sp);
        let p = self.p.as_mut().unwrap();
        p.step += 1;
        let t = p.step as i32;
        let bc1 = 1.0 - 0.9f32.powi(t);
        let bc2 = 1.0 - 0.999f32.powi(t);
        let lens = p.lens();
        for i in 0..4 {
            let n = lens[i];
            k::adam::launch(
                &self.client,
                grid(n),
                dim(),
                arg(&p.t[i], n),
                arg(&grads[i], n),
                arg(&p.m[i], n),
                arg(&p.v[i], n),
                n as u32,
                sp.lr[i] / bc1,
                1.0 / bc2.sqrt(),
            );
        }
        self.mark("adam");
    }

    fn render(&mut self, view: &View, opts: &RenderOpts) -> RenderOut {
        let (n, c0) = {
            let p = self.params();
            (p.n, p.c)
        };
        let npix = (view.width * view.height) as usize;
        let (feat, c) = if opts.id_colors {
            if self.p.as_ref().unwrap().id_colors.is_none() {
                let cols: Vec<f32> = (0..n).flat_map(|i| crate::vis::id_color(i as u32)).collect();
                let h = self.upload(&cols);
                self.p.as_mut().unwrap().id_colors = Some(h);
            }
            (self.params().id_colors.clone().unwrap(), 3)
        } else {
            (self.params().t[3].clone(), c0)
        };
        if n == 0 {
            return RenderOut { width: view.width, height: view.height, channels: c as u32, image: vec![0.0; npix * c], aux: if opts.aux == Aux::None { vec![] } else { vec![-1.0; npix * 2] } };
        }
        let eff = self.params().t.clone();
        let b = self.bin(&eff, view, true);
        let (img, _, aux) = self.raster(&b, &feat, c, view, opts, false, false);
        let image = self.download(&img, npix * c);
        let aux = if opts.aux != Aux::None { self.download(&aux, npix * 2) } else { Vec::new() };
        RenderOut { width: view.width, height: view.height, channels: c as u32, image, aux }
    }

    fn eval(&mut self, level: usize, pixel_center: bool) -> (f64, f64) {
        let view = self.train_view(level, pixel_center);
        let c = self.params().c;
        let eff = self.params().t.clone();
        let b = self.bin(&eff, &view, false);
        let (img, _, _) = self.raster(&b, &eff[3], c, &view, &RenderOpts::default(), false, true);
        let t = &self.targets[level];
        let total = (t.w * t.h) as usize * c;
        let [map, ..] = self.ssim_pass(&img, t, 0.0, false, true);
        let cubes = grid_cubes(total);
        let part = self.client.empty(cubes * 2 * 4);
        k::eval_partials::launch(&self.client, grid(total), dim(), arg(&map, total), arg(&img, total), arg(&t.img, total), arg(&part, cubes * 2), total as u32);
        let v = self.download(&part, cubes * 2);
        let (mut s, mut e) = (0f64, 0f64);
        for ch in v.chunks(2) {
            s += ch[0] as f64;
            e += ch[1] as f64;
        }
        (crate::metrics::psnr_from_mse(e / total as f64), s / total as f64)
    }

    fn grads(&mut self, sp: &StepParams) -> Grads {
        let g = self.forward_backward(sp);
        let lens = self.params().lens();
        Grads {
            xy: self.download(&g[0], lens[0]),
            scale: self.download(&g[1], lens[1]),
            rot: self.download(&g[2], lens[2]),
            feat: self.download(&g[3], lens[3]),
        }
    }

    fn sync(&mut self) {
        let _ = cubecl::future::block_on(self.client.sync());
    }

    fn take_hits(&mut self) -> Vec<u32> {
        let n = self.params().n;
        if n == 0 {
            return Vec::new();
        }
        let b = self.client.read_one_unchecked(self.params().hits.clone());
        let hits = u32::from_bytes(&b)[..n].to_vec();
        let fresh = self.zeros_u32(n);
        self.p.as_mut().unwrap().hits = fresh;
        hits
    }

    fn relocate(&mut self, idx: &[usize], new: &Gaussians) {
        if idx.is_empty() {
            return;
        }
        let mut g = self.gaussians();
        let (lens, c) = (self.params().lens(), self.params().c);
        let mut m: [Vec<f32>; 4] = std::array::from_fn(|i| self.download(&self.params().m[i], lens[i]));
        let mut v: [Vec<f32>; 4] = std::array::from_fn(|i| self.download(&self.params().v[i], lens[i]));
        for (j, &i) in idx.iter().enumerate() {
            copy_gaussian(&mut g, i, new, j);
            clear_moments(&mut m, i, c);
            clear_moments(&mut v, i, c);
        }
        let t = [self.upload(&g.xy), self.upload(&g.scale), self.upload(&g.rot), self.upload(&g.feat)];
        let m = m.map(|x| self.upload(&x));
        let v = v.map(|x| self.upload(&x));
        let p = self.p.as_mut().unwrap();
        p.t = t;
        p.m = m;
        p.v = v;
    }
}
