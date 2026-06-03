use ndarray::{Array2, Array3, s};
use rayon::prelude::*;

/// Convert an RGB Array3 to grayscale Array2 using weighted luminance.
/// Weights: 0.299*R + 0.587*G + 0.114*B
pub fn rgb_to_gray(img: &Array3<u8>) -> Array2<u8> {
    let (h, w, _) = img.dim();
    let mut out = Array2::<u8>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let r = img[[y, x, 0]] as f32;
            let g = img[[y, x, 1]] as f32;
            let b = img[[y, x, 2]] as f32;
            out[[y, x]] = (0.299 * r + 0.587 * g + 0.114 * b).round().min(255.0).max(0.0) as u8;
        }
    }
    out
}

/// Ensure an image is grayscale. If it's RGB, convert it.
pub fn ensure_gray(img: &ImageData) -> Array2<u8> {
    match img {
        ImageData::Gray(g) => g.clone(),
        ImageData::Rgb(rgb) => rgb_to_gray(rgb),
    }
}

/// Unified image data type that can be either grayscale or RGB.
#[derive(Clone, Debug)]
pub enum ImageData {
    Gray(Array2<u8>),
    Rgb(Array3<u8>),
}

impl ImageData {
    pub fn width(&self) -> usize {
        match self {
            ImageData::Gray(a) => a.dim().1,
            ImageData::Rgb(a) => a.dim().1,
        }
    }

    pub fn height(&self) -> usize {
        match self {
            ImageData::Gray(a) => a.dim().0,
            ImageData::Rgb(a) => a.dim().0,
        }
    }



    /// Get the flat RGBA pixel data for egui texture upload.
    pub fn to_rgba_vec(&self) -> Vec<u8> {
        match self {
            ImageData::Gray(g) => {
                let (h, w) = g.dim();
                let mut rgba = Vec::with_capacity(h * w * 4);
                for y in 0..h {
                    for x in 0..w {
                        let v = g[[y, x]];
                        rgba.push(v);
                        rgba.push(v);
                        rgba.push(v);
                        rgba.push(255);
                    }
                }
                rgba
            }
            ImageData::Rgb(rgb) => {
                let (h, w, _) = rgb.dim();
                let mut rgba = Vec::with_capacity(h * w * 4);
                for y in 0..h {
                    for x in 0..w {
                        rgba.push(rgb[[y, x, 0]]);
                        rgba.push(rgb[[y, x, 1]]);
                        rgba.push(rgb[[y, x, 2]]);
                        rgba.push(255);
                    }
                }
                rgba
            }
        }
    }

    /// Compute 256-bin histogram. For RGB, flattens all channels.
    pub fn histogram(&self) -> [u32; 256] {
        let mut hist = [0u32; 256];
        match self {
            ImageData::Gray(g) => {
                for &v in g.iter() {
                    hist[v as usize] += 1;
                }
            }
            ImageData::Rgb(rgb) => {
                for &v in rgb.iter() {
                    hist[v as usize] += 1;
                }
            }
        }
        hist
    }

    /// Flip horizontally (mirror).
    pub fn flip_horizontal(&self) -> ImageData {
        match self {
            ImageData::Gray(g) => {
                let (h, w) = g.dim();
                let mut out = Array2::<u8>::zeros((h, w));
                for y in 0..h {
                    for x in 0..w {
                        out[[y, x]] = g[[y, w - 1 - x]];
                    }
                }
                ImageData::Gray(out)
            }
            ImageData::Rgb(rgb) => {
                let (h, w, c) = rgb.dim();
                let mut out = Array3::<u8>::zeros((h, w, c));
                for y in 0..h {
                    for x in 0..w {
                        for ch in 0..c {
                            out[[y, x, ch]] = rgb[[y, w - 1 - x, ch]];
                        }
                    }
                }
                ImageData::Rgb(out)
            }
        }
    }

    /// Rotate 90° clockwise, k times.
    pub fn rotate90(&self, k: usize) -> ImageData {
        let k = k % 4;
        if k == 0 {
            return self.clone();
        }
        let mut result = self.clone();
        for _ in 0..k {
            result = result.rotate90_once();
        }
        result
    }

    fn rotate90_once(&self) -> ImageData {
        match self {
            ImageData::Gray(g) => {
                let (h, w) = g.dim();
                let mut out = Array2::<u8>::zeros((w, h));
                for y in 0..h {
                    for x in 0..w {
                        out[[x, h - 1 - y]] = g[[y, x]];
                    }
                }
                ImageData::Gray(out)
            }
            ImageData::Rgb(rgb) => {
                let (h, w, c) = rgb.dim();
                let mut out = Array3::<u8>::zeros((w, h, c));
                for y in 0..h {
                    for x in 0..w {
                        for ch in 0..c {
                            out[[x, h - 1 - y, ch]] = rgb[[y, x, ch]];
                        }
                    }
                }
                ImageData::Rgb(out)
            }
        }
    }
}

/// Load an image file into ImageData.
pub fn load_image(path: &str) -> Result<ImageData, String> {
    let img = image::open(path).map_err(|e| format!("Failed to load image: {}", e))?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw = rgb.into_raw();
    let arr = Array3::from_shape_vec((h as usize, w as usize, 3), raw)
        .map_err(|e| format!("Array conversion failed: {}", e))?;
    Ok(ImageData::Rgb(arr))
}

/// Load an image as grayscale (for mask usage).
pub fn load_image_gray(path: &str) -> Result<Array2<u8>, String> {
    let img = image::open(path).map_err(|e| format!("Failed to load image: {}", e))?;
    let gray = img.to_luma8();
    let (w, h) = gray.dimensions();
    let raw = gray.into_raw();
    Array2::from_shape_vec((h as usize, w as usize), raw)
        .map_err(|e| format!("Array conversion failed: {}", e))
}

/// Apply a per-channel filter function to an ImageData.
/// If the image is grayscale, applies directly.
/// If RGB, applies to each channel independently (potentially in parallel).
pub fn apply_per_channel<F>(img: &ImageData, f: F) -> ImageData
where
    F: Fn(&Array2<u8>) -> Array2<u8> + Send + Sync,
{
    match img {
        ImageData::Gray(g) => ImageData::Gray(f(g)),
        ImageData::Rgb(rgb) => {
            let (h, w, _) = rgb.dim();
            // Extract channels
            let ch0 = rgb.slice(s![.., .., 0]).to_owned();
            let ch1 = rgb.slice(s![.., .., 1]).to_owned();
            let ch2 = rgb.slice(s![.., .., 2]).to_owned();

            // Process in parallel using rayon
            let channels: Vec<Array2<u8>> = [ch0, ch1, ch2]
                .into_par_iter()
                .map(|ch| f(&ch))
                .collect();

            let mut out = Array3::<u8>::zeros((h, w, 3));
            for y in 0..h {
                for x in 0..w {
                    out[[y, x, 0]] = channels[0][[y, x]];
                    out[[y, x, 1]] = channels[1][[y, x]];
                    out[[y, x, 2]] = channels[2][[y, x]];
                }
            }
            ImageData::Rgb(out)
        }
    }
}
