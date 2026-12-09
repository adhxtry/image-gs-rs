use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use igs::config::{FitConfig, Preset};
use igs::device::DeviceChoice;
use igs::engine::{Backend, View};
use igs::format::{self, IgsFile};
use igs::gaussians::{Bits, Gaussians};
use igs::image_io::{self, ImageF32};
use igs::train::{self, Event, FitHooks};
use igs::vis::{self, VisMode};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "igs", version, about = "Image-GS: images as 2D Gaussians (encode, render, view, sample)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct DeviceArgs {
    /// Compute device. `auto` prefers CUDA, then HIP, Metal, Vulkan, DX12, other wgpu, CPU.
    #[arg(long, value_enum, default_value_t = DeviceChoice::Auto, global = true)]
    device: DeviceChoice,
    /// GPU index for CUDA/HIP when there are several.
    #[arg(long, default_value_t = 0, global = true)]
    gpu: usize,
}

#[derive(Args, Clone)]
struct EncodeOpts {
    /// Target bits per pixel (Gaussians only, as in the paper).
    #[arg(long, conflicts_with = "num_gaussians")]
    bpp: Option<f64>,
    /// Number of Gaussians (default 10000 when neither this nor --bpp is given).
    #[arg(short = 'n', long)]
    num_gaussians: Option<usize>,
    /// Speed/quality preset.
    #[arg(long, value_enum, default_value_t = Preset::Fast)]
    preset: Preset,
    /// Override the step count.
    #[arg(long)]
    steps: Option<usize>,
    /// Stop after this many seconds (e.g. 5 or 2.5).
    #[arg(long)]
    time_budget: Option<f64>,
    /// Stop once this PSNR (dB) is reached.
    #[arg(long)]
    target_psnr: Option<f64>,
    /// Straight-through quantization while training.
    #[arg(long)]
    quantize: bool,
    /// Bits for every attribute (file and --quantize). 32 = raw floats.
    #[arg(long)]
    bits: Option<u8>,
    #[arg(long)]
    pos_bits: Option<u8>,
    #[arg(long)]
    scale_bits: Option<u8>,
    #[arg(long)]
    rot_bits: Option<u8>,
    #[arg(long)]
    feat_bits: Option<u8>,
    /// TOML file with any FitConfig fields (applied after the preset).
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    seed: Option<u64>,
    /// Start with all Gaussians (no error-guided growth).
    #[arg(long)]
    no_progressive: bool,
    /// Constant learning rates, no early stop.
    #[arg(long)]
    no_lr_schedule: bool,
    /// Never move dead Gaussians (those in no pixel's top-K) to high-error spots.
    #[arg(long)]
    no_relocate: bool,
    /// Evaluate at pixel centers (fixes the reference's half-pixel shift).
    #[arg(long)]
    pixel_center: bool,
    /// Write a PNG every N steps in --vis-mode to --vis-dir.
    #[arg(long, default_value_t = 0)]
    vis_every: usize,
    #[arg(long, value_enum, default_value_t = VisMode::Ellipses)]
    vis_mode: VisMode,
    #[arg(long, default_value = "vis")]
    vis_dir: PathBuf,
    /// Less output.
    #[arg(short, long)]
    quiet: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Fit Gaussians to an image (or a directory of 1/3-channel maps = texture stack).
    Encode {
        input: PathBuf,
        /// Output .igs file (or directory with --batch).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Treat a directory input as many separate images, not one texture stack.
        #[arg(long)]
        batch: bool,
        /// Also write the decoded image here.
        #[arg(long)]
        render: Option<PathBuf>,
        /// Watch the encode live in the viewer, starting in this mode.
        #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "render")]
        view: Option<VisMode>,
        #[command(flatten)]
        opts: EncodeOpts,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Decode a .igs file to PNG, at any resolution, or draw a visualization mode.
    Render {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Output height (width follows the aspect ratio).
        #[arg(long)]
        height: Option<u32>,
        /// Output width (height follows unless also given).
        #[arg(long)]
        width: Option<u32>,
        #[arg(long, value_enum, default_value_t = VisMode::Render)]
        vis: VisMode,
        /// Outline contour in standard deviations (ellipses mode).
        #[arg(long, default_value_t = 1.0)]
        contour: f32,
        /// Overlay opacity (ellipses mode).
        #[arg(long, default_value_t = 0.8)]
        overlay: f32,
        /// Original image: prints PSNR/SSIM, and enables the error mode.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// First channel shown for texture stacks.
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Interactive viewer for a .igs file, or encode an image and watch it live.
    View {
        input: PathBuf,
        #[arg(long)]
        compare: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = VisMode::Render)]
        mode: VisMode,
        #[command(flatten)]
        opts: EncodeOpts,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Print information about a .igs file or an image.
    Info { input: PathBuf },
    /// Evaluate a .igs file at UV points ("u v" per line, or raw f32 pairs with .bin).
    Sample {
        input: PathBuf,
        #[arg(long)]
        uv: PathBuf,
        /// Output: text (one color per line) or raw f32 with .bin.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Timing: rendering and random reads of a .igs file, or encoding a set of images.
    Bench {
        input: PathBuf,
        /// Encode every image in the input directory at all three presets.
        #[arg(long)]
        encode: bool,
        /// Number of random reads to time.
        #[arg(long, default_value_t = 1_000_000)]
        random_reads: usize,
        #[arg(long)]
        bpp: Option<f64>,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// List compute devices and which runtime `auto` will pick.
    Devices,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn open(dev: &DeviceArgs, verbose: bool) -> Result<Box<dyn Backend>> {
    let b = igs::device::open_backend_indexed(dev.device, dev.gpu, verbose)?;
    if verbose {
        eprintln!("device: {}", b.name());
    }
    Ok(b)
}

fn build_config(o: &EncodeOpts) -> Result<FitConfig> {
    let mut cfg = FitConfig::preset(o.preset);
    if let Some(p) = &o.config {
        let file = FitConfig::load_toml(p)?;
        // Preset fields are overridden by anything the file sets explicitly.
        let text = std::fs::read_to_string(p)?;
        let table: toml::Table = toml::from_str(&text)?;
        let mut merged = toml::Table::try_from(&cfg)?;
        for (k, v) in table {
            merged.insert(k, v);
        }
        cfg = merged.try_into().unwrap_or(file);
    }
    if o.bpp.is_some() {
        cfg.bpp = o.bpp;
        cfg.num_gaussians = None;
    }
    if o.num_gaussians.is_some() {
        cfg.num_gaussians = o.num_gaussians;
    }
    if let Some(s) = o.steps {
        cfg.max_steps = s;
        if cfg.progressive {
            // Keep growth inside the requested step count.
            let grow_steps = (s as f64 * 0.4) as usize;
            cfg.add_steps = (grow_steps / cfg.add_times.max(1)).max(1);
            cfg.post_min_steps = s.saturating_sub(cfg.add_steps * cfg.add_times);
            cfg.coarse_steps = cfg.coarse_steps.min(s / 5);
        }
    }
    cfg.time_budget = o.time_budget.or(cfg.time_budget);
    cfg.target_psnr = o.target_psnr.or(cfg.target_psnr);
    cfg.quantize |= o.quantize;
    if let Some(b) = o.bits {
        cfg.bits = Bits::uniform(b);
    }
    if let Some(b) = o.pos_bits {
        cfg.bits.pos = b;
    }
    if let Some(b) = o.scale_bits {
        cfg.bits.scale = b;
    }
    if let Some(b) = o.rot_bits {
        cfg.bits.rot = b;
    }
    if let Some(b) = o.feat_bits {
        cfg.bits.feat = b;
    }
    if let Some(s) = o.seed {
        cfg.seed = s;
    }
    cfg.progressive &= !o.no_progressive;
    cfg.lr_schedule &= !o.no_lr_schedule;
    if o.no_relocate {
        cfg.relocate_every = 0;
    }
    cfg.pixel_center |= o.pixel_center;
    cfg.bits.validate()?;
    Ok(cfg)
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Encode { input, output, batch, render, view, opts, dev } => {
            if let Some(mode) = view {
                return view_encode(&input, None, mode, &opts, &dev);
            }
            if batch || (input.is_dir() && output.as_ref().is_some_and(|o| o.extension().is_none() || o.is_dir())) {
                ensure!(input.is_dir(), "--batch needs a directory");
                let out_dir = output.unwrap_or_else(|| input.join("igs"));
                let files = image_io::list_images(&input)?;
                ensure!(!files.is_empty(), "no images in {}", input.display());
                let mut backend = open(&dev, !opts.quiet)?;
                for f in files {
                    let out = out_dir.join(f.file_stem().unwrap()).with_extension("igs");
                    encode_one(backend.as_mut(), &f, &out, None, &opts)?;
                }
                Ok(())
            } else {
                let out = output.unwrap_or_else(|| input.with_extension("igs"));
                let mut backend = open(&dev, !opts.quiet)?;
                encode_one(backend.as_mut(), &input, &out, render.as_deref(), &opts)
            }
        }
        Cmd::Render { input, output, height, width, vis, contour, overlay, compare, channel, dev } => {
            render_cmd(&input, &output, height, width, vis, contour, overlay, compare.as_deref(), channel, &dev)
        }
        Cmd::View { input, compare, mode, opts, dev } => {
            if input.extension().and_then(|e| e.to_str()) == Some("igs") {
                view_file(&input, compare.as_deref(), mode, &dev)
            } else {
                view_encode(&input, compare.as_deref(), mode, &opts, &dev)
            }
        }
        Cmd::Info { input } => info(&input),
        Cmd::Sample { input, uv, output } => sample_cmd(&input, &uv, &output),
        Cmd::Bench { input, encode, random_reads, bpp, dev } => {
            if encode {
                bench_encode(&input, bpp, &dev)
            } else {
                bench_file(&input, random_reads, &dev)
            }
        }
        Cmd::Devices => {
            println!("runtimes in this build, in `auto` order:");
            for (name, r) in igs::device::report() {
                match r {
                    Ok(desc) => println!("  ok    {name:<14} {desc}"),
                    Err(e) => println!("  --    {name:<14} {e}"),
                }
            }
            let b = igs::device::open_backend(DeviceChoice::Auto)?;
            println!("auto -> {}", b.name());
            Ok(())
        }
    }
}

fn printer(quiet: bool) -> impl FnMut(&Event) {
    move |e: &Event| {
        if quiet {
            return;
        }
        match e {
            Event::Eval { step, n, psnr, ssim, secs } => eprintln!("  step {step:>6}  N {n:>8}  PSNR {psnr:6.2} dB  SSIM {ssim:.4}  {secs:7.2}s"),
            Event::Grow { step, added, n } => eprintln!("  step {step:>6}  +{added} Gaussians -> {n}"),
            Event::Decay { step, lr_scale } => eprintln!("  step {step:>6}  learning rates x{lr_scale}"),
            Event::Relocate { step, moved, .. } => eprintln!("  step {step:>6}  moved {moved} dead Gaussians"),
            Event::Level { step, width, height } => eprintln!("  step {step:>6}  training at {width}x{height}"),
            Event::Snapshot { .. } => {}
        }
    }
}

fn encode_one(backend: &mut dyn Backend, input: &Path, out: &Path, render: Option<&Path>, opts: &EncodeOpts) -> Result<()> {
    let img = image_io::load(input)?;
    let cfg = build_config(opts)?;
    let n = train::target_count(&cfg, &img)?;
    if !opts.quiet {
        eprintln!(
            "encoding {} ({}x{}x{}, {} map(s)) with {} Gaussians, preset {:?}",
            input.display(),
            img.width,
            img.height,
            img.channels,
            img.groups.len(),
            n,
            opts.preset
        );
    }
    let mut print = printer(opts.quiet);
    let vis_every = opts.vis_every;
    let vis_mode = opts.vis_mode;
    let vis_dir = opts.vis_dir.clone();
    let mut snapshots: Vec<(usize, Gaussians)> = Vec::new();
    let mut on_event = |e: &Event| {
        if let Event::Snapshot { step, gaussians } = e {
            snapshots.push((*step, gaussians.clone()));
        }
        print(e);
    };
    let hooks = FitHooks { on_event: Some(&mut on_event), snapshot_every: vis_every, should_stop: None };
    let t0 = Instant::now();
    let res = train::fit(backend, &img, &cfg, hooks)?;
    let secs = t0.elapsed().as_secs_f64();

    if vis_every > 0 {
        let reference = image_io::ImageF32::clone(&img);
        for (step, g) in &snapshots {
            backend.set_gaussians(g);
            let path = vis_dir.join(format!("step_{step:06}.png"));
            write_vis(backend, g, &View::identity(g.width, g.height).with_pixel_center(cfg.pixel_center), vis_mode, 1.0, 0.8, Some(&reference.data), 0, &path)?;
        }
    }

    let file = IgsFile { gaussians: res.gaussians.clone(), bits: cfg.bits, groups: img.groups.clone(), bit_depth: img.bit_depth, pixel_center: cfg.pixel_center };
    let bytes = format::save(out, &file)?;
    // Check what the file decodes to.
    let decoded = format::load(out)?;
    backend.set_gaussians(&decoded.gaussians);
    let view = View::identity(img.width, img.height).with_pixel_center(cfg.pixel_center);
    let r = backend.render(&view, &Default::default());
    let clamped: Vec<f32> = r.image.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let psnr = igs::metrics::psnr(&clamped, &img.data);
    let (ssim, _) = igs::metrics::ssim(&clamped, &img.data, img.width as usize, img.height as usize, img.channels as usize, false);
    let px = img.pixels() as f64;
    let paper_bpp = (res.gaussians.len() as f64 * cfg.bits.per_gaussian(img.channels) as f64) / px;
    println!(
        "{} -> {}: {} Gaussians, {} steps in {:.2}s ({:.2} ms/step), PSNR {:.2} dB, SSIM {:.4}, {:.3} bpp (file {:.3} bpp, {} bytes)",
        input.display(),
        out.display(),
        res.gaussians.len(),
        res.steps,
        secs,
        1000.0 * res.secs / res.steps.max(1) as f64,
        psnr,
        ssim,
        paper_bpp,
        bytes as f64 * 8.0 / px,
        bytes
    );
    if let Some(p) = render {
        let mut o = ImageF32::new(img.width, img.height, img.channels, clamped);
        o.groups = img.groups.clone();
        o.bit_depth = img.bit_depth;
        for p in image_io::save_image(p, &o)? {
            eprintln!("wrote {}", p.display());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_vis(backend: &mut dyn Backend, g: &Gaussians, view: &View, mode: VisMode, contour: f32, overlay: f32, reference: Option<&[f32]>, channel: usize, path: &Path) -> Result<()> {
    let r = backend.render(view, &mode.render_opts(contour));
    let px = vis::compose(mode, &r, &vis::ComposeOpts { channel, overlay, feat: Some(&g.feat), reference, ..Default::default() });
    let data: Vec<f32> = px.iter().flatten().copied().collect();
    image_io::save_png(path, &data, view.width, view.height, 3, false)
}

#[allow(clippy::too_many_arguments)]
fn render_cmd(input: &Path, output: &Path, height: Option<u32>, width: Option<u32>, mode: VisMode, contour: f32, overlay: f32, compare: Option<&Path>, channel: usize, dev: &DeviceArgs) -> Result<()> {
    let f = format::load(input)?;
    let g = &f.gaussians;
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, ((w as f64 / g.width as f64) * g.height as f64).round().max(1.0) as u32),
        (None, Some(h)) => (((h as f64 / g.height as f64) * g.width as f64).round().max(1.0) as u32, h),
        (None, None) => (g.width, g.height),
    };
    let mut backend = open(dev, false)?;
    backend.set_gaussians(g);
    let view = View::resized(g.width, g.height, w, h).with_pixel_center(f.pixel_center);
    let reference = match compare {
        Some(p) => {
            let r = image_io::load(p)?;
            ensure!(r.channels == g.channels, "compare image has {} channels, file has {}", r.channels, g.channels);
            Some(if (r.width, r.height) == (w, h) { r } else { resize_to(&r, w, h) })
        }
        None => None,
    };
    let t0 = Instant::now();
    if mode == VisMode::Render {
        let r = backend.render(&view, &Default::default());
        let mut o = ImageF32::new(w, h, g.channels, r.image.iter().map(|v| v.clamp(0.0, 1.0)).collect());
        o.groups = f.groups.clone();
        o.bit_depth = f.bit_depth;
        if let Some(rf) = &reference {
            let psnr = igs::metrics::psnr(&o.data, &rf.data);
            let (ssim, _) = igs::metrics::ssim(&o.data, &rf.data, w as usize, h as usize, g.channels as usize, false);
            println!("PSNR {psnr:.2} dB, SSIM {ssim:.4}");
        }
        for p in image_io::save_image(output, &o)? {
            println!("wrote {} ({w}x{h}, {:.1} ms)", p.display(), t0.elapsed().as_secs_f64() * 1000.0);
        }
    } else {
        if mode == VisMode::Error && reference.is_none() {
            bail!("--vis error needs --compare <original image>");
        }
        write_vis(backend.as_mut(), g, &view, mode, contour, overlay, reference.as_ref().map(|r| r.data.as_slice()), channel, output)?;
        println!("wrote {} ({w}x{h}, {})", output.display(), mode.label());
    }
    Ok(())
}

/// Bilinear resize (for comparing against renders at another resolution).
fn resize_to(img: &ImageF32, w: u32, h: u32) -> ImageF32 {
    let c = img.channels as usize;
    let mut out = vec![0f32; (w * h) as usize * c];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let sx = ((x as f32 + 0.5) * img.width as f32 / w as f32 - 0.5).clamp(0.0, img.width as f32 - 1.0);
            let sy = ((y as f32 + 0.5) * img.height as f32 / h as f32 - 0.5).clamp(0.0, img.height as f32 - 1.0);
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(img.width as usize - 1), (y0 + 1).min(img.height as usize - 1));
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            for ch in 0..c {
                let at = |xx: usize, yy: usize| img.data[(yy * img.width as usize + xx) * c + ch];
                out[(y * w as usize + x) * c + ch] =
                    (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy;
            }
        }
    }
    ImageF32::new(w, h, img.channels, out)
}

fn info(input: &Path) -> Result<()> {
    if input.extension().and_then(|e| e.to_str()) == Some("igs") {
        let f = format::load(input)?;
        let g = &f.gaussians;
        let bytes = std::fs::metadata(input)?.len();
        let px = (g.width * g.height) as f64;
        let bpg = f.bits.per_gaussian(g.channels);
        let paper_bpp = g.len() as f64 * bpg as f64 / px;
        let sampler = igs::sample::Sampler::new(g, f.pixel_center);
        println!("file          {}", input.display());
        println!("image         {}x{}, {} channel(s), maps {:?}, {}-bit source", g.width, g.height, g.channels, f.groups, f.bit_depth);
        println!("gaussians     {}", g.len());
        println!("bits          pos {} scale {} rot {} feat {} ({bpg} per Gaussian)", f.bits.pos, f.bits.scale, f.bits.rot, f.bits.feat);
        println!("paper bpp     {paper_bpp:.4}  (bppc {:.4})", paper_bpp / g.channels as f64);
        println!("file bpp      {:.4}  ({bytes} bytes)", bytes as f64 * 8.0 / px);
        println!("index bpp     {:.4}  (tile index, if stored; {:.1} Gaussians/tile)", sampler.index_bytes() as f64 * 8.0 / px, sampler.mean_reads());
        let raw = px * g.channels as f64 * f.bit_depth as f64 / 8.0;
        println!("compression   {:.1}x vs. raw {}-bit", raw / bytes as f64, f.bit_depth);
        println!("pixel center  {}", f.pixel_center);
        let view = igs::engine::View::identity(g.width, g.height).with_pixel_center(f.pixel_center);
        let u = igs::engine::cpu::usage(g, &view);
        let n = g.len().max(1) as f64;
        let share = |k: usize| format!("{k} ({:.1}%)", 100.0 * k as f64 / n);
        let outside: Vec<bool> = (0..g.len()).map(|i| !(0.0..=1.0).contains(&g.xy[2 * i]) || !(0.0..=1.0).contains(&g.xy[2 * i + 1])).collect();
        let dead = (0..g.len()).filter(|&i| u.hits[i] == 0).count();
        let dead_out = (0..g.len()).filter(|&i| u.hits[i] == 0 && outside[i]).count();
        let weak = (0..g.len()).filter(|&i| u.weight[i] < 1.0).count();
        let mut ws = u.weight.clone();
        ws.sort_by(f32::total_cmp);
        let q = |p: f64| ws.get(((ws.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
        println!("usage         (weight = pixels' worth of color a Gaussian supplies at its own resolution)");
        println!("  in no top-K   {} ({} with center outside the image)", share(dead), dead_out);
        println!("  weight < 1 px {}", share(weak));
        println!("  center out    {}", share(outside.iter().filter(|&&o| o).count()));
        println!("  weight p10/p50/p90  {:.2} / {:.1} / {:.1}", q(0.1), q(0.5), q(0.9));
        println!("  tile entries  {} ({:.1}% in no pixel's top-K, {:.1}% outside 3σ for the whole tile)", u.entries, 100.0 * u.unused_entries as f64 / u.entries.max(1) as f64, 100.0 * u.outside_3sigma as f64 / u.entries.max(1) as f64);
    } else {
        let img = image_io::load(input)?;
        println!("image     {}", input.display());
        println!("size      {}x{}", img.width, img.height);
        println!("channels  {} (maps {:?})", img.channels, img.groups);
        println!("bit depth {}", img.bit_depth);
        let n = igs::gaussians::gaussians_for_bpp(1.0, img.width, img.height, img.channels, &Bits::default());
        println!("at 16-bit attributes: {n} Gaussians per 1.0 bpp");
    }
    Ok(())
}

fn read_uv(path: &Path) -> Result<Vec<[f32; 2]>> {
    if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        let b = std::fs::read(path)?;
        ensure!(b.len() % 8 == 0, "binary UV file must hold f32 pairs");
        Ok(b.chunks(8).map(|c| [f32::from_le_bytes(c[..4].try_into().unwrap()), f32::from_le_bytes(c[4..].try_into().unwrap())]).collect())
    } else {
        let s = std::fs::read_to_string(path)?;
        s.lines()
            .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
            .map(|l| {
                let v: Vec<f32> = l.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()).map(|t| t.parse()).collect::<Result<_, _>>()?;
                ensure!(v.len() >= 2, "need two numbers per line: {l}");
                Ok([v[0], v[1]])
            })
            .collect()
    }
}

fn sample_cmd(input: &Path, uv: &Path, output: &Path) -> Result<()> {
    let f = format::load(input)?;
    let s = igs::sample::Sampler::new(&f.gaussians, f.pixel_center);
    let pts = read_uv(uv)?;
    let t0 = Instant::now();
    let cols = s.sample_many(&pts);
    let dt = t0.elapsed().as_secs_f64();
    let c = f.gaussians.channels as usize;
    if output.extension().and_then(|e| e.to_str()) == Some("bin") {
        std::fs::write(output, bytemuck::cast_slice(&cols))?;
    } else {
        let mut s = String::new();
        for p in cols.chunks(c) {
            s.push_str(&p.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(" "));
            s.push('\n');
        }
        std::fs::write(output, s)?;
    }
    println!("sampled {} points in {:.2} ms ({:.1} M samples/s)", pts.len(), dt * 1000.0, pts.len() as f64 / dt / 1e6);
    Ok(())
}

fn bench_file(input: &Path, reads: usize, dev: &DeviceArgs) -> Result<()> {
    let f = format::load(input)?;
    let g = &f.gaussians;
    let mut backend = open(dev, true)?;
    backend.set_gaussians(g);
    let view = View::identity(g.width, g.height).with_pixel_center(f.pixel_center);
    backend.render(&view, &Default::default()); // compile
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        backend.render(&view, &Default::default());
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!("render {}x{}: {:.2} ms/frame ({:.0} fps, including readback)", g.width, g.height, dt * 1000.0, 1.0 / dt);
    let s = igs::sample::Sampler::new(g, f.pixel_center);
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let pts: Vec<[f32; 2]> = (0..reads).map(|_| [rng.random(), rng.random()]).collect();
    let t0 = Instant::now();
    let cols = s.sample_many(&pts);
    let dt = t0.elapsed().as_secs_f64();
    std::hint::black_box(cols);
    println!("random reads (CPU): {:.1} M/s, {:.1} Gaussians per read, index {:.1} KiB", reads as f64 / dt / 1e6, s.mean_reads(), s.index_bytes() as f64 / 1024.0);
    Ok(())
}

fn bench_encode(dir: &Path, bpp: Option<f64>, dev: &DeviceArgs) -> Result<()> {
    let files = if dir.is_dir() { image_io::list_images(dir)? } else { vec![dir.to_path_buf()] };
    ensure!(!files.is_empty(), "no images found");
    let mut backend = open(dev, true)?;
    println!("{:<28} {:>9} {:>9} {:>8} {:>9} {:>8}", "image", "preset", "steps", "secs", "PSNR", "SSIM");
    for f in &files {
        let img = image_io::load(f)?;
        for preset in [Preset::Fast, Preset::Balanced, Preset::Quality] {
            let mut cfg = FitConfig::preset(preset);
            cfg.bpp = Some(bpp.unwrap_or(0.5));
            let res = train::fit(backend.as_mut(), &img, &cfg, FitHooks::default()).context("fit")?;
            println!(
                "{:<28} {:>9} {:>9} {:>8.2} {:>9.2} {:>8.4}",
                f.file_name().unwrap().to_string_lossy(),
                format!("{preset:?}").to_lowercase(),
                res.steps,
                res.secs,
                res.psnr,
                res.ssim
            );
        }
    }
    Ok(())
}

#[cfg(feature = "viewer")]
fn view_file(input: &Path, compare: Option<&Path>, mode: VisMode, dev: &DeviceArgs) -> Result<()> {
    let f = format::load(input)?;
    let reference = compare.map(image_io::load).transpose()?;
    let backend = open(dev, true)?;
    igs::viewer::run_static(backend, f, reference, mode)
}

#[cfg(feature = "viewer")]
fn view_encode(input: &Path, compare: Option<&Path>, mode: VisMode, opts: &EncodeOpts, dev: &DeviceArgs) -> Result<()> {
    let img = image_io::load(input)?;
    let _ = compare;
    let cfg = build_config(opts)?;
    let train_backend = open(dev, true)?;
    let view_backend = open(dev, false)?;
    igs::viewer::run_live(train_backend, view_backend, img, cfg, mode)
}

#[cfg(not(feature = "viewer"))]
fn view_file(_: &Path, _: Option<&Path>, _: VisMode, _: &DeviceArgs) -> Result<()> {
    bail!("this build has no viewer (enable the `viewer` feature); use `igs render --vis` instead")
}

#[cfg(not(feature = "viewer"))]
fn view_encode(_: &Path, _: Option<&Path>, _: VisMode, _: &EncodeOpts, _: &DeviceArgs) -> Result<()> {
    bail!("this build has no viewer (enable the `viewer` feature); use `encode --vis-every` instead")
}
