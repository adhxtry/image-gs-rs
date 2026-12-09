//! `igs view`: an egui window that renders Gaussians at screen resolution, with
//! visualization modes (V cycles, 1–6 pick, Space toggles back to the render),
//! zoom (wheel) / pan (drag), a hover tooltip, and live encoding.

use crate::config::FitConfig;
use crate::engine::{Backend, View};
use crate::format::IgsFile;
use crate::gaussians::Gaussians;
use crate::image_io::ImageF32;
use crate::sample::Sampler;
use crate::train::{self, Event, FitHooks};
use crate::vis::{self, VisMode};
use anyhow::{Result, anyhow};
use eframe::egui;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

enum LiveMsg {
    Event(Event),
    Done(Result<Gaussians, String>),
}

struct Live {
    rx: mpsc::Receiver<LiveMsg>,
    stop: Arc<AtomicBool>,
    step: usize,
    psnr: f64,
    ssim: f64,
    secs: f64,
    log: Vec<String>,
    done: bool,
    /// Ids added by the last growth event, flashed for a moment.
    flash_from: usize,
    flash_until: Option<Instant>,
    cfg: FitConfig,
    out_path: std::path::PathBuf,
}

struct App {
    backend: Box<dyn Backend>,
    g: Gaussians,
    pixel_center: bool,
    groups: Vec<u8>,
    bit_depth: u8,
    reference: Option<ImageF32>,
    mode: VisMode,
    toggle_mode: VisMode,
    contour: f32,
    overlay: f32,
    channel: usize,
    /// Screen pixels per image pixel.
    zoom: f32,
    /// Image coordinate at the center of the view.
    center: [f32; 2],
    fitted: bool,
    texture: Option<egui::TextureHandle>,
    last_key: Option<(u32, u32, VisMode, [u32; 2], u32, u32, u32, u32, usize)>,
    version: u32,
    render_ms: f64,
    sampler: Option<(u32, Sampler)>,
    live: Option<Live>,
    status: String,
}

impl App {
    fn new(backend: Box<dyn Backend>, g: Gaussians, pixel_center: bool, groups: Vec<u8>, bit_depth: u8, reference: Option<ImageF32>, mode: VisMode) -> Self {
        let mut backend = backend;
        backend.set_gaussians(&g);
        Self {
            backend,
            center: [g.width as f32 / 2.0, g.height as f32 / 2.0],
            g,
            pixel_center,
            groups,
            bit_depth,
            reference,
            mode,
            toggle_mode: if mode == VisMode::Render { VisMode::Ellipses } else { mode },
            contour: 1.0,
            overlay: 0.8,
            channel: 0,
            zoom: 1.0,
            fitted: false,
            texture: None,
            last_key: None,
            version: 0,
            render_ms: 0.0,
            sampler: None,
            live: None,
            status: String::new(),
        }
    }

    fn set_gaussians(&mut self, g: Gaussians) {
        self.backend.set_gaussians(&g);
        self.g = g;
        self.version += 1;
    }

    fn poll_live(&mut self) {
        let Some(live) = self.live.as_mut() else { return };
        let mut latest: Option<Gaussians> = None;
        while let Ok(m) = live.rx.try_recv() {
            match m {
                LiveMsg::Event(Event::Snapshot { step, gaussians }) => {
                    live.step = step;
                    latest = Some(gaussians);
                }
                LiveMsg::Event(Event::Eval { step, n, psnr, ssim, secs }) => {
                    live.step = step;
                    live.psnr = psnr;
                    live.ssim = ssim;
                    live.secs = secs;
                    live.log.push(format!("step {step}: N {n}, {psnr:.2} dB, SSIM {ssim:.4}"));
                }
                LiveMsg::Event(Event::Grow { step, added, n }) => {
                    live.log.push(format!("step {step}: +{added} Gaussians -> {n}"));
                    live.flash_from = n - added;
                    live.flash_until = Some(Instant::now() + std::time::Duration::from_millis(1500));
                }
                LiveMsg::Event(Event::Decay { step, lr_scale }) => live.log.push(format!("step {step}: learning rates x{lr_scale}")),
                LiveMsg::Event(Event::Relocate { step, moved, .. }) => live.log.push(format!("step {step}: moved {moved} dead Gaussians")),
                LiveMsg::Event(Event::Level { step, width, height }) => live.log.push(format!("step {step}: training at {width}x{height}")),
                LiveMsg::Done(r) => {
                    live.done = true;
                    match r {
                        Ok(g) => {
                            live.log.push("done".into());
                            latest = Some(g);
                        }
                        Err(e) => live.log.push(format!("failed: {e}")),
                    }
                }
            }
        }
        if live.log.len() > 200 {
            live.log.drain(..live.log.len() - 200);
        }
        if let Some(g) = latest {
            self.set_gaussians(g);
        }
    }

    fn view_for(&self, w: u32, h: u32) -> View {
        let z = self.zoom;
        View {
            width: w,
            height: h,
            zoom: [z, z],
            offset: [self.center[0] * z - w as f32 / 2.0, self.center[1] * z - h as f32 / 2.0],
        }
        .with_pixel_center(self.pixel_center)
    }

    fn render(&mut self, ctx: &egui::Context, w: u32, h: u32) {
        let flashing = self.live.as_ref().and_then(|l| l.flash_until).is_some_and(|t| Instant::now() < t);
        let key = (w, h, self.mode, [self.zoom.to_bits(), self.center[0].to_bits() ^ self.center[1].to_bits().rotate_left(7)], self.contour.to_bits(), self.overlay.to_bits(), self.version, flashing as u32, self.channel);
        if self.last_key == Some(key) && self.texture.is_some() {
            return;
        }
        self.last_key = Some(key);
        let t0 = Instant::now();
        let view = self.view_for(w, h);
        let r = self.backend.render(&view, &self.mode.render_opts(self.contour));
        let reference = if self.mode == VisMode::Error { self.reference.as_ref().map(|img| resample(img, &view)) } else { None };
        let mut px = vis::compose(
            self.mode,
            &r,
            &vis::ComposeOpts { channel: self.channel, overlay: self.overlay, feat: Some(&self.g.feat), reference: reference.as_deref(), dot_px: 2.5 },
        );
        // Newly added Gaussians flash in the ellipse and center views.
        if flashing && matches!(self.mode, VisMode::Centers) {
            let from = self.live.as_ref().unwrap().flash_from as f32;
            for (i, p) in px.iter_mut().enumerate() {
                if r.aux[2 * i] >= from && r.aux[2 * i + 1] <= 3.5 {
                    *p = [1.0, 0.1, 0.9];
                }
            }
        }
        let rgb = vis::to_rgb8(&px);
        let img = egui::ColorImage::from_rgb([w as usize, h as usize], &rgb);
        match &mut self.texture {
            Some(t) => t.set(img, egui::TextureOptions::NEAREST),
            None => self.texture = Some(ctx.load_texture("igs-view", img, egui::TextureOptions::NEAREST)),
        }
        self.render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    fn sampler(&mut self) -> &Sampler {
        if self.sampler.as_ref().map(|s| s.0) != Some(self.version) {
            self.sampler = Some((self.version, Sampler::new(&self.g, self.pixel_center)));
        }
        &self.sampler.as_ref().unwrap().1
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("image-gs");
        ui.label(format!("{}", self.backend.name()));
        ui.label(format!("{}×{}×{}  ·  {} Gaussians", self.g.width, self.g.height, self.g.channels, self.g.len()));
        ui.separator();
        egui::ComboBox::from_label("mode").selected_text(self.mode.label()).show_ui(ui, |ui| {
            for m in VisMode::ALL {
                ui.selectable_value(&mut self.mode, m, m.label());
            }
        });
        ui.label("V: next mode · 1–6: pick · Space: toggle");
        ui.add(egui::Slider::new(&mut self.contour, 0.5..=3.0).text("contour σ"));
        ui.add(egui::Slider::new(&mut self.overlay, 0.0..=1.0).text("overlay"));
        if self.g.channels > 3 {
            let max = self.g.channels as usize - 1;
            ui.add(egui::Slider::new(&mut self.channel, 0..=max).text("first channel"));
            ui.label(format!("maps {:?}", self.groups));
        }
        ui.horizontal(|ui| {
            if ui.button("fit").clicked() {
                self.fitted = false;
            }
            if ui.button("1:1").clicked() {
                self.zoom = 1.0;
            }
        });
        ui.label(format!("zoom {:.2}×  ·  {:.1} ms/frame", self.zoom, self.render_ms));
        if self.mode == VisMode::Error && self.reference.is_none() {
            ui.colored_label(egui::Color32::YELLOW, "error mode needs --compare");
        }
        if let Some(live) = &mut self.live {
            ui.separator();
            ui.strong(if live.done { "encode finished" } else { "encoding…" });
            ui.label(format!("step {}  ·  {:.2} dB  ·  SSIM {:.4}  ·  {:.1}s", live.step, live.psnr, live.ssim, live.secs));
            if !live.done && ui.button("stop").clicked() {
                live.stop.store(true, Ordering::Relaxed);
            }
            if live.done && ui.button(format!("save {}", live.out_path.display())).clicked() {
                let f = IgsFile { gaussians: self.g.clone(), bits: live.cfg.bits, groups: self.groups.clone(), bit_depth: self.bit_depth, pixel_center: self.pixel_center };
                self.status = match crate::format::save(&live.out_path, &f) {
                    Ok(b) => format!("saved {} bytes", b),
                    Err(e) => format!("save failed: {e}"),
                };
            }
            egui::ScrollArea::vertical().max_height(220.0).stick_to_bottom(true).show(ui, |ui| {
                for l in &live.log {
                    ui.monospace(l);
                }
            });
        }
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
    }
}

/// Nearest-neighbor sample of `img` for every pixel of `view`.
fn resample(img: &ImageF32, view: &View) -> Vec<f32> {
    let c = img.channels as usize;
    let mut out = vec![0f32; (view.width * view.height) as usize * c];
    for y in 0..view.height as usize {
        for x in 0..view.width as usize {
            let u = (x as f32 + view.offset[0]) / view.zoom[0];
            let v = (y as f32 + view.offset[1]) / view.zoom[1];
            let (iu, iv) = (u.round() as i64, v.round() as i64);
            if iu >= 0 && iv >= 0 && (iu as u32) < img.width && (iv as u32) < img.height {
                let s = (iv as usize * img.width as usize + iu as usize) * c;
                out[(y * view.width as usize + x) * c..][..c].copy_from_slice(&img.data[s..s + c]);
            }
        }
    }
    out
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_live();
        let ctx = ui.ctx().clone();

        ui.input(|i| {
            if i.key_pressed(egui::Key::V) {
                self.mode = self.mode.next();
            }
            if i.key_pressed(egui::Key::Space) {
                if self.mode == VisMode::Render {
                    self.mode = self.toggle_mode;
                } else {
                    self.toggle_mode = self.mode;
                    self.mode = VisMode::Render;
                }
            }
            let keys = [egui::Key::Num1, egui::Key::Num2, egui::Key::Num3, egui::Key::Num4, egui::Key::Num5, egui::Key::Num6];
            for (k, m) in keys.iter().zip(VisMode::ALL) {
                if i.key_pressed(*k) {
                    self.mode = m;
                }
            }
        });

        egui::Panel::right("controls").default_size(280.0).show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(egui::Color32::from_gray(24))).show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let ppp = ctx.pixels_per_point();
            let (w, h) = (((rect.width() * ppp).round() as u32).max(1), ((rect.height() * ppp).round() as u32).max(1));
            if !self.fitted {
                self.zoom = (w as f32 / self.g.width as f32).min(h as f32 / self.g.height as f32);
                self.center = [self.g.width as f32 / 2.0, self.g.height as f32 / 2.0];
                self.fitted = true;
            }
            let resp = ui.interact(rect, ui.scope_id().with("canvas"), egui::Sense::click_and_drag());
            if resp.dragged() {
                let d = resp.drag_delta() * ppp;
                self.center[0] -= d.x / self.zoom;
                self.center[1] -= d.y / self.zoom;
            }
            if let Some(pos) = resp.hover_pos() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll != 0.0 {
                    // Zoom about the cursor.
                    let sx = (pos.x - rect.min.x) * ppp;
                    let sy = (pos.y - rect.min.y) * ppp;
                    let before = [(sx - w as f32 / 2.0) / self.zoom + self.center[0], (sy - h as f32 / 2.0) / self.zoom + self.center[1]];
                    self.zoom = (self.zoom * (scroll * 0.003).exp()).clamp(0.01, 400.0);
                    self.center = [before[0] - (sx - w as f32 / 2.0) / self.zoom, before[1] - (sy - h as f32 / 2.0) / self.zoom];
                }
            }
            self.render(&ctx, w, h);
            if let Some(t) = &self.texture {
                ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
            }
            if let Some(pos) = resp.hover_pos() {
                let view = self.view_for(w, h);
                let sx = (pos.x - rect.min.x) * ppp;
                let sy = (pos.y - rect.min.y) * ppp;
                // The image coordinate this screen pixel evaluates (view.offset already
                // holds the half-pixel shift), then the sampler's pixel coordinate.
                let ix = (sx + view.offset[0]) / self.zoom;
                let iy = (sy + view.offset[1]) / self.zoom;
                let shift = if self.pixel_center { 0.5 } else { 0.0 };
                let c = self.g.channels as usize;
                let contributors = self.sampler().contributors(ix - shift, iy - shift);
                let feat = &self.g.feat;
                resp.on_hover_ui_at_pointer(|ui| {
                    ui.monospace(format!("pixel ({:.1}, {:.1})", ix, iy));
                    for (id, a, wgt) in contributors.iter().take(10) {
                        let f = &feat[*id as usize * c..*id as usize * c + c];
                        let fs: Vec<String> = f.iter().take(4).map(|v| format!("{v:.3}")).collect();
                        ui.monospace(format!("#{id:<7} α {a:.3}  w {wgt:.3}  [{}]", fs.join(", ")));
                    }
                });
            }
        });

        let live_running = self.live.as_ref().is_some_and(|l| !l.done);
        let flashing = self.live.as_ref().and_then(|l| l.flash_until).is_some_and(|t| Instant::now() < t);
        if live_running || flashing {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }
}

fn options(title: &str) -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 860.0]).with_title(title),
        ..Default::default()
    }
}

pub fn run_static(backend: Box<dyn Backend>, f: IgsFile, reference: Option<ImageF32>, mode: VisMode) -> Result<()> {
    let app = App::new(backend, f.gaussians, f.pixel_center, f.groups, f.bit_depth, reference, mode);
    eframe::run_native("igs view", options("igs view"), Box::new(|_| Ok(Box::new(app)))).map_err(|e| anyhow!("viewer: {e}"))
}

pub fn run_live(train_backend: Box<dyn Backend>, view_backend: Box<dyn Backend>, img: ImageF32, cfg: FitConfig, mode: VisMode) -> Result<()> {
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let img2 = img.clone();
    let cfg2 = cfg.clone();
    std::thread::spawn(move || {
        let mut backend = train_backend;
        let tx2 = tx.clone();
        let mut on_event = move |e: &Event| {
            let _ = tx2.send(LiveMsg::Event(e.clone()));
        };
        let should_stop = move || stop2.load(Ordering::Relaxed);
        let hooks = FitHooks { on_event: Some(&mut on_event), snapshot_every: 20, should_stop: Some(&should_stop) };
        let r = train::fit(backend.as_mut(), &img2, &cfg2, hooks).map(|r| r.gaussians).map_err(|e| e.to_string());
        let _ = tx.send(LiveMsg::Done(r));
    });
    let mut g = Gaussians::new(img.width, img.height, img.channels);
    // Start with an empty set; the first snapshot arrives after a few steps.
    g.width = img.width;
    let mut app = App::new(view_backend, g, cfg.pixel_center, img.groups.clone(), img.bit_depth, Some(img), mode);
    app.live = Some(Live {
        rx,
        stop,
        step: 0,
        psnr: 0.0,
        ssim: 0.0,
        secs: 0.0,
        log: Vec::new(),
        done: false,
        flash_from: 0,
        flash_until: None,
        cfg,
        out_path: std::path::PathBuf::from("live.igs"),
    });
    eframe::run_native("igs encode (live)", options("igs encode (live)"), Box::new(|_| Ok(Box::new(app)))).map_err(|e| anyhow!("viewer: {e}"))
}
