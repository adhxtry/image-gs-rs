//! Visualization modes: turning a render plus its aux channel into RGB.

use crate::engine::{Aux, RenderOpts, RenderOut};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Default)]
pub enum VisMode {
    /// The decoded image.
    #[default]
    Render,
    /// Dimmed render with each Gaussian's contour drawn on top.
    Ellipses,
    /// Every Gaussian's color replaced by a fixed color from its id.
    Ids,
    /// Render with a dot at each Gaussian center.
    Centers,
    /// Heatmap of used top-K slots per pixel.
    Topk,
    /// |render − original| heatmap (needs the original image).
    Error,
}

impl VisMode {
    pub const ALL: [VisMode; 6] = [VisMode::Render, VisMode::Ellipses, VisMode::Ids, VisMode::Centers, VisMode::Topk, VisMode::Error];

    pub fn label(self) -> &'static str {
        match self {
            VisMode::Render => "Render",
            VisMode::Ellipses => "Ellipses",
            VisMode::Ids => "ID colors",
            VisMode::Centers => "Centers",
            VisMode::Topk => "Top-K count",
            VisMode::Error => "Error",
        }
    }

    pub fn next(self) -> VisMode {
        let i = Self::ALL.iter().position(|&m| m == self).unwrap();
        Self::ALL[(i + 1) % Self::ALL.len()]
    }

    /// What the rasterizer must produce for this mode.
    pub fn render_opts(self, contour_sigma: f32) -> RenderOpts {
        let mut o = RenderOpts { contour_sigma, ..Default::default() };
        match self {
            VisMode::Ellipses => o.aux = Aux::Outline,
            VisMode::Centers => o.aux = Aux::Centers,
            VisMode::Topk => o.aux = Aux::TopK,
            VisMode::Ids => o.id_colors = true,
            _ => {}
        }
        o
    }
}

/// A stable, well-spread color for Gaussian `id`.
pub fn id_color(id: u32) -> [f32; 3] {
    let mut x = id.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    let hue = (x & 0xFFFF) as f32 / 65535.0;
    let sat = 0.55 + 0.45 * ((x >> 16) & 0xFF) as f32 / 255.0;
    let val = 0.65 + 0.35 * ((x >> 24) & 0xFF) as f32 / 255.0;
    hsv(hue, sat, val)
}

fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    match i as i32 % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Polynomial approximation of the "turbo" colormap, t in [0,1].
pub fn heat(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    let g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    let b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// RGB view of channels `ch0..ch0+3` (or one channel as gray) of an HWC image.
pub fn display_rgb(img: &[f32], c: usize, ch0: usize) -> Vec<[f32; 3]> {
    img.chunks(c)
        .map(|p| {
            if c >= ch0 + 3 {
                [p[ch0], p[ch0 + 1], p[ch0 + 2]].map(|v| v.clamp(0.0, 1.0))
            } else {
                let v = p[ch0.min(c - 1)].clamp(0.0, 1.0);
                [v, v, v]
            }
        })
        .collect()
}

pub struct ComposeOpts<'a> {
    /// Channel offset for texture stacks (first of three shown).
    pub channel: usize,
    /// Overlay opacity for ellipses / centers.
    pub overlay: f32,
    /// Gaussian colors (for centers), N×C.
    pub feat: Option<&'a [f32]>,
    /// Reference image (same view) for the error mode.
    pub reference: Option<&'a [f32]>,
    /// Dot radius for centers, in output pixels.
    pub dot_px: f32,
}

impl Default for ComposeOpts<'_> {
    fn default() -> Self {
        Self { channel: 0, overlay: 0.8, feat: None, reference: None, dot_px: 2.5 }
    }
}

/// Final RGB pixels for `mode` from a render made with `mode.render_opts()`.
pub fn compose(mode: VisMode, r: &RenderOut, o: &ComposeOpts) -> Vec<[f32; 3]> {
    let c = r.channels as usize;
    let base = display_rgb(&r.image, c, if mode == VisMode::Ids { 0 } else { o.channel });
    match mode {
        VisMode::Render | VisMode::Ids => base,
        VisMode::Ellipses => base
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let a = r.aux[2 * i] * o.overlay;
                let dim = p.map(|v| v * 0.45);
                let line = [1.0, 0.85, 0.1];
                [0, 1, 2].map(|k| dim[k] * (1.0 - a) + line[k] * a)
            })
            .collect(),
        VisMode::Centers => base
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let id = r.aux[2 * i];
                let d = r.aux[2 * i + 1];
                if id < 0.0 || d > o.dot_px + 1.0 {
                    return p.map(|v| v * 0.6);
                }
                let col = match o.feat {
                    Some(f) => {
                        let g = id as usize;
                        let s = &f[g * c..g * c + c];
                        display_rgb(s, c, o.channel)[0]
                    }
                    None => id_color(id as u32),
                };
                if d <= o.dot_px { col } else { [0.0, 0.0, 0.0] }
            })
            .map(|v| v)
            .collect(),
        VisMode::Topk => r.aux.chunks(2).map(|a| heat(a[0] / crate::gaussians::TOPK as f32)).collect(),
        VisMode::Error => match o.reference {
            Some(refimg) => r
                .image
                .chunks(c)
                .zip(refimg.chunks(c))
                .map(|(a, b)| {
                    let e = a.iter().zip(b).map(|(x, y)| (x.clamp(0.0, 1.0) - y).abs()).sum::<f32>() / c as f32;
                    heat((e * 5.0).sqrt())
                })
                .collect(),
            None => base,
        },
    }
}

pub fn to_rgb8(px: &[[f32; 3]]) -> Vec<u8> {
    px.iter().flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect()
}
