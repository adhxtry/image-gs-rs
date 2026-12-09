//! Image loading/saving, texture stacks, resampling and blur. Images are HWC f32 in [0,1].

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ImageF32 {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// Row-major, channels interleaved (HWC).
    pub data: Vec<f32>,
    /// Bits per channel of the source (8 or 16), for the "uncompressed" report.
    pub bit_depth: u8,
    /// Channel count of each map the image was joined from (`[3]` for one RGB image).
    pub groups: Vec<u8>,
}

impl ImageF32 {
    pub fn new(width: u32, height: u32, channels: u32, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), (width * height * channels) as usize);
        Self { width, height, channels, data, bit_depth: 8, groups: vec![channels as u8] }
    }

    pub fn pixels(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub fn clamped(&self) -> ImageF32 {
        let mut o = self.clone();
        o.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        o
    }

    /// Box-filter downsample by 2 (output size rounds up).
    pub fn downsample2(&self) -> ImageF32 {
        let (w, h, c) = (self.width as usize, self.height as usize, self.channels as usize);
        let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
        let mut out = vec![0f32; w2 * h2 * c];
        for y in 0..h2 {
            for x in 0..w2 {
                for ch in 0..c {
                    let mut s = 0.0;
                    let mut n = 0.0;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let (sx, sy) = (2 * x + dx, 2 * y + dy);
                            if sx < w && sy < h {
                                s += self.data[(sy * w + sx) * c + ch];
                                n += 1.0;
                            }
                        }
                    }
                    out[(y * w2 + x) * c + ch] = s / n;
                }
            }
        }
        let mut o = ImageF32::new(w2 as u32, h2 as u32, self.channels, out);
        o.bit_depth = self.bit_depth;
        o.groups = self.groups.clone();
        o
    }
}

/// Load one image file, or a directory of 1- or 3-channel maps joined into one stack.
pub fn load(path: &Path) -> Result<ImageF32> {
    if path.is_dir() {
        load_stack(path)
    } else {
        load_file(path)
    }
}

pub fn is_image_file(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
        Some("png" | "jpg" | "jpeg" | "tif" | "tiff" | "bmp" | "tga" | "webp")
    )
}

pub fn list_images(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_image_file(p))
        .collect();
    files.sort();
    Ok(files)
}

pub fn load_file(path: &Path) -> Result<ImageF32> {
    let img = image::open(path).with_context(|| format!("reading {}", path.display()))?;
    use image::DynamicImage as D;
    let (w, h) = (img.width(), img.height());
    let (channels, bit_depth, data): (u32, u8, Vec<f32>) = match img {
        D::ImageLuma8(b) => (1, 8, b.into_raw().iter().map(|&v| v as f32 / 255.0).collect()),
        D::ImageLuma16(b) => (1, 16, b.into_raw().iter().map(|&v| v as f32 / 65535.0).collect()),
        D::ImageLumaA8(b) => (1, 8, b.into_raw().chunks(2).map(|p| p[0] as f32 / 255.0).collect()),
        D::ImageLumaA16(b) => (1, 16, b.into_raw().chunks(2).map(|p| p[0] as f32 / 65535.0).collect()),
        D::ImageRgb8(b) => (3, 8, b.into_raw().iter().map(|&v| v as f32 / 255.0).collect()),
        D::ImageRgb16(b) => (3, 16, b.into_raw().iter().map(|&v| v as f32 / 65535.0).collect()),
        D::ImageRgba8(b) => {
            let raw = b.into_raw();
            if raw.chunks(4).all(|p| p[3] == 255) {
                (3, 8, raw.chunks(4).flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0)).collect())
            } else {
                (4, 8, raw.iter().map(|&v| v as f32 / 255.0).collect())
            }
        }
        D::ImageRgba16(b) => {
            let raw = b.into_raw();
            if raw.chunks(4).all(|p| p[3] == 65535) {
                (3, 16, raw.chunks(4).flat_map(|p| p[..3].iter().map(|&v| v as f32 / 65535.0)).collect())
            } else {
                (4, 16, raw.iter().map(|&v| v as f32 / 65535.0).collect())
            }
        }
        D::ImageRgb32F(b) => (3, 16, b.into_raw().iter().map(|v| v.clamp(0.0, 1.0)).collect()),
        D::ImageRgba32F(b) => (4, 16, b.into_raw().iter().map(|v| v.clamp(0.0, 1.0)).collect()),
        other => {
            let b = other.to_rgb8();
            (3, 8, b.into_raw().iter().map(|&v| v as f32 / 255.0).collect())
        }
    };
    let mut o = ImageF32::new(w, h, channels, data);
    o.bit_depth = bit_depth;
    Ok(o)
}

/// Texture stack: every image in `dir` (sorted), each 1 or 3 channels, same size.
pub fn load_stack(dir: &Path) -> Result<ImageF32> {
    let files = list_images(dir)?;
    ensure!(!files.is_empty(), "no images in {}", dir.display());
    let maps: Vec<ImageF32> = files.iter().map(|f| load_file(f)).collect::<Result<_>>()?;
    let (w, h) = (maps[0].width, maps[0].height);
    let mut groups = Vec::new();
    for (m, f) in maps.iter().zip(&files) {
        ensure!(m.width == w && m.height == h, "{} is {}x{}, expected {w}x{h}", f.display(), m.width, m.height);
        ensure!(m.channels == 1 || m.channels == 3, "{} has {} channels; stacks take 1- or 3-channel maps", f.display(), m.channels);
        groups.push(m.channels as u8);
    }
    let c: u32 = groups.iter().map(|&g| g as u32).sum();
    ensure!(c <= crate::gaussians::MAX_CHANNELS, "stack has {c} channels, at most {} supported", crate::gaussians::MAX_CHANNELS);
    let mut data = Vec::with_capacity((w * h * c) as usize);
    for p in 0..(w * h) as usize {
        for m in &maps {
            let mc = m.channels as usize;
            data.extend_from_slice(&m.data[p * mc..(p + 1) * mc]);
        }
    }
    let mut o = ImageF32::new(w, h, c, data);
    o.bit_depth = maps.iter().map(|m| m.bit_depth).max().unwrap_or(8);
    o.groups = groups;
    Ok(o)
}

/// Save HWC f32 data as PNG. 1, 2, 3 or 4 channels; 16-bit when `sixteen`.
pub fn save_png(path: &Path, data: &[f32], w: u32, h: u32, c: u32, sixteen: bool) -> Result<()> {
    use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let q8 = |v: &f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let q16 = |v: &f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
    macro_rules! save {
        ($px:ident, $f:expr) => {{
            let buf: Vec<_> = data.iter().map($f).collect();
            ImageBuffer::<$px<_>, _>::from_raw(w, h, buf).context("buffer size")?.save(path)?
        }};
    }
    match (c, sixteen) {
        (1, false) => save!(Luma, q8),
        (1, true) => save!(Luma, q16),
        (2, false) => save!(LumaA, q8),
        (2, true) => save!(LumaA, q16),
        (3, false) => save!(Rgb, q8),
        (3, true) => save!(Rgb, q16),
        (4, false) => save!(Rgba, q8),
        (4, true) => save!(Rgba, q16),
        _ => bail!("cannot save {c} channels to one PNG"),
    }
    Ok(())
}

/// Save an image, splitting a texture stack into one PNG per map
/// (`out.png` → `out_0.png`, `out_1.png`, ...).
pub fn save_image(path: &Path, img: &ImageF32) -> Result<Vec<PathBuf>> {
    let sixteen = img.bit_depth > 8;
    if img.groups.len() <= 1 && img.channels <= 4 {
        save_png(path, &img.data, img.width, img.height, img.channels, sixteen)?;
        return Ok(vec![path.to_path_buf()]);
    }
    let groups: Vec<u32> = if img.groups.iter().map(|&g| g as u32).sum::<u32>() == img.channels {
        img.groups.iter().map(|&g| g as u32).collect()
    } else {
        vec![1; img.channels as usize]
    };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let mut paths = Vec::new();
    let mut c0 = 0usize;
    let c = img.channels as usize;
    for (i, &g) in groups.iter().enumerate() {
        let g = g as usize;
        let data: Vec<f32> = img.data.chunks(c).flat_map(|p| p[c0..c0 + g].iter().copied()).collect();
        let p = path.with_file_name(format!("{stem}_{i}.png"));
        save_png(&p, &data, img.width, img.height, g as u32, sixteen)?;
        paths.push(p);
        c0 += g;
    }
    Ok(paths)
}

/// torchvision `gaussian_blur`: reflect padding, kernel size `k`, default σ rule.
pub fn gaussian_blur(img: &ImageF32, k: usize) -> ImageF32 {
    if k < 2 {
        return img.clone();
    }
    let sigma = 0.3 * ((k as f32 - 1.0) * 0.5 - 1.0) + 0.8;
    let half = (k / 2) as isize;
    let mut kern: Vec<f32> = (0..k).map(|i| {
        let x = i as f32 - half as f32;
        (-(x * x) / (2.0 * sigma * sigma)).exp()
    }).collect();
    let s: f32 = kern.iter().sum();
    kern.iter_mut().for_each(|v| *v /= s);
    let (w, h, c) = (img.width as isize, img.height as isize, img.channels as usize);
    // torchvision pads with "reflect".
    let reflect = |i: isize, n: isize| -> isize {
        if n == 1 {
            return 0;
        }
        let mut i = i;
        while i < 0 || i >= n {
            if i < 0 {
                i = -i;
            }
            if i >= n {
                i = 2 * (n - 1) - i;
            }
        }
        i
    };
    let mut tmp = vec![0f32; img.data.len()];
    use rayon::prelude::*;
    tmp.par_chunks_mut(w as usize * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            for ch in 0..c {
                let mut acc = 0.0;
                for (t, kv) in kern.iter().enumerate() {
                    let sx = reflect(x + t as isize - half, w);
                    acc += kv * img.data[((y as isize * w + sx) as usize) * c + ch];
                }
                row[x as usize * c + ch] = acc;
            }
        }
    });
    let mut out = vec![0f32; img.data.len()];
    out.par_chunks_mut(w as usize * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            for ch in 0..c {
                let mut acc = 0.0;
                for (t, kv) in kern.iter().enumerate() {
                    let sy = reflect(y as isize + t as isize - half, h);
                    acc += kv * tmp[((sy * w + x) as usize) * c + ch];
                }
                row[x as usize * c + ch] = acc;
            }
        }
    });
    let mut o = img.clone();
    o.data = out;
    o
}

/// Blur kernel size used by error-guided growth: `round(sqrt(H·W) // 400)`, at
/// least 3 and odd when non-zero.
pub fn growth_blur_kernel(w: u32, h: u32) -> usize {
    let k = ((w as f64 * h as f64).sqrt() / 400.0).floor() as usize;
    if k == 0 {
        0
    } else {
        let k = k.max(3);
        if k % 2 == 0 { k + 1 } else { k }
    }
}
