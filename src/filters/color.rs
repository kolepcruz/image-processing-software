use crate::image_utils::{ImageData, apply_per_channel, ensure_gray};
use ndarray::Array3;

/// Convert an image to grayscale using luminance weights 0.299R + 0.587G + 0.114B.
/// Always returns ImageData::Gray.
pub fn rgb_to_grayscale(img: &ImageData) -> ImageData {
    ImageData::Gray(ensure_gray(img))
}

/// Keep only the specified channel (0=R, 1=G, 2=B), zeroing others.
/// If the input is already grayscale, returns it as-is.
/// Returns ImageData::Rgb.
pub fn keep_single_color(img: &ImageData, channel: usize) -> ImageData {
    match img {
        ImageData::Gray(g) => ImageData::Gray(g.clone()),
        ImageData::Rgb(rgb) => {
            let (h, w, _) = rgb.dim();
            let mut out = Array3::<u8>::zeros((h, w, 3));
            for y in 0..h {
                for x in 0..w {
                    out[[y, x, channel]] = rgb[[y, x, channel]];
                }
            }
            ImageData::Rgb(out)
        }
    }
}

/// Binarize an image: pixel values >= threshold become 255, otherwise 0.
/// Applies to every channel independently.
pub fn binarize(img: &ImageData, threshold: u8) -> ImageData {
    apply_per_channel(img, |ch| {
        ch.mapv(|v| if v >= threshold { 255 } else { 0 })
    })
}

/// Apply gamma correction: normalize to [0,1], raise to power gamma, scale back to [0,255].
/// Applies per-channel via apply_per_channel.
pub fn gamma_correction(img: &ImageData, gamma: f32) -> ImageData {
    apply_per_channel(img, |ch| {
        ch.mapv(|v| {
            let normalized = v as f32 / 255.0;
            let corrected = normalized.powf(gamma);
            (corrected * 255.0).round().min(255.0).max(0.0) as u8
        })
    })
}

/// Histogram equalization using CDF-based mapping.
/// Applies per-channel via apply_per_channel.
pub fn histogram_equalization(img: &ImageData) -> ImageData {
    apply_per_channel(img, |ch| {
        let (h, w) = ch.dim();
        let total = (h * w) as f32;

        // Build histogram
        let mut hist = [0u32; 256];
        for &v in ch.iter() {
            hist[v as usize] += 1;
        }

        // Build CDF
        let mut cdf = [0u32; 256];
        cdf[0] = hist[0];
        for i in 1..256 {
            cdf[i] = cdf[i - 1] + hist[i];
        }

        // Find the minimum non-zero CDF value
        let cdf_min = cdf.iter().copied().find(|&v| v > 0).unwrap_or(0);

        // Build lookup table
        let mut lut = [0u8; 256];
        let denom = total - cdf_min as f32;
        if denom > 0.0 {
            for i in 0..256 {
                let val = ((cdf[i] as f32 - cdf_min as f32) / denom * 255.0).round();
                lut[i] = val.min(255.0).max(0.0) as u8;
            }
        }

        // Apply lookup table
        ch.mapv(|v| lut[v as usize])
    })
}
