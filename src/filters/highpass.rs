use super::convolution::{convolve, convolve_f32, clip_to_u8, gaussian_kernel};
use ndarray::Array2;
use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// 1. Laplacian
// ---------------------------------------------------------------------------
pub fn laplacian(img: &Array2<u8>) -> Array2<u8> {
    let kernel = Array2::from_shape_vec(
        (3, 3),
        vec![0.0, 1.0, 0.0,
             1.0, -4.0, 1.0,
             0.0, 1.0, 0.0],
    ).unwrap();
    convolve(img, &kernel)
}

// ---------------------------------------------------------------------------
// 2. Sharpen
// ---------------------------------------------------------------------------
pub fn sharpen(img: &Array2<u8>) -> Array2<u8> {
    let kernel = Array2::from_shape_vec(
        (3, 3),
        vec![0.0, -1.0, 0.0,
            -1.0, 5.0, -1.0,
             0.0, -1.0, 0.0],
    ).unwrap();
    convolve(img, &kernel)
}

// ---------------------------------------------------------------------------
// Helper: Sobel gradients (f32) – also used by ascii art module
// ---------------------------------------------------------------------------
pub fn sobel_gradients(img: &Array2<u8>) -> (Array2<f32>, Array2<f32>) {
    let kx = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0, 0.0, 1.0,
             -2.0, 0.0, 2.0,
             -1.0, 0.0, 1.0],
    ).unwrap();
    let ky = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0, -2.0, -1.0,
              0.0,  0.0,  0.0,
              1.0,  2.0,  1.0],
    ).unwrap();
    let gx = convolve_f32(img, &kx);
    let gy = convolve_f32(img, &ky);
    (gx, gy)
}

// ---------------------------------------------------------------------------
// 3. Sobel Edge Detection
// ---------------------------------------------------------------------------
pub fn sobel_edge(img: &Array2<u8>) -> Array2<u8> {
    let (gx, gy) = sobel_gradients(img);
    let mag = magnitude(&gx, &gy);
    clip_to_u8(&mag)
}

// ---------------------------------------------------------------------------
// 4. Prewitt Edge Detection
// ---------------------------------------------------------------------------
pub fn prewitt_edge(img: &Array2<u8>) -> Array2<u8> {
    let kx = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0, 0.0, 1.0,
             -1.0, 0.0, 1.0,
             -1.0, 0.0, 1.0],
    ).unwrap();
    let ky = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0, -1.0, -1.0,
              0.0,  0.0,  0.0,
              1.0,  1.0,  1.0],
    ).unwrap();
    let gx = convolve_f32(img, &kx);
    let gy = convolve_f32(img, &ky);
    let mag = magnitude(&gx, &gy);
    clip_to_u8(&mag)
}

// ---------------------------------------------------------------------------
// 5. Standard High Pass
// ---------------------------------------------------------------------------
pub fn high_pass(img: &Array2<u8>) -> Array2<u8> {
    let kernel = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0, -1.0, -1.0,
             -1.0,  8.0, -1.0,
             -1.0, -1.0, -1.0],
    ).unwrap();
    convolve(img, &kernel)
}

// ---------------------------------------------------------------------------
// 6. High Boost
// ---------------------------------------------------------------------------
pub fn high_boost(img: &Array2<u8>, a: f32) -> Array2<u8> {
    let center = 9.0 * a - 1.0;
    let kernel = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0 / 9.0, -1.0 / 9.0, -1.0 / 9.0,
             -1.0 / 9.0, center / 9.0, -1.0 / 9.0,
             -1.0 / 9.0, -1.0 / 9.0, -1.0 / 9.0],
    ).unwrap();
    convolve(img, &kernel)
}

// ---------------------------------------------------------------------------
// 7. Scharr Edge Detection
// ---------------------------------------------------------------------------
pub fn scharr_edge(img: &Array2<u8>) -> Array2<u8> {
    let kx = Array2::from_shape_vec(
        (3, 3),
        vec![-3.0,  0.0,  3.0,
            -10.0,  0.0, 10.0,
             -3.0,  0.0,  3.0],
    ).unwrap();
    let ky = Array2::from_shape_vec(
        (3, 3),
        vec![-3.0, -10.0, -3.0,
              0.0,   0.0,  0.0,
              3.0,  10.0,  3.0],
    ).unwrap();
    let gx = convolve_f32(img, &kx);
    let gy = convolve_f32(img, &ky);
    let mag = magnitude(&gx, &gy);
    clip_to_u8(&mag)
}

// ---------------------------------------------------------------------------
// 8. Roberts Cross Edge Detection
// ---------------------------------------------------------------------------
pub fn roberts_cross(img: &Array2<u8>) -> Array2<u8> {
    // Embed 2×2 Roberts kernels into 3×3 (top-left corner)
    let k1 = Array2::from_shape_vec(
        (3, 3),
        vec![ 1.0,  0.0, 0.0,
              0.0, -1.0, 0.0,
              0.0,  0.0, 0.0],
    ).unwrap();
    let k2 = Array2::from_shape_vec(
        (3, 3),
        vec![ 0.0,  1.0, 0.0,
             -1.0,  0.0, 0.0,
              0.0,  0.0, 0.0],
    ).unwrap();
    let g1 = convolve_f32(img, &k1);
    let g2 = convolve_f32(img, &k2);
    let mag = magnitude(&g1, &g2);
    clip_to_u8(&mag)
}

// ---------------------------------------------------------------------------
// 9. Canny Edge Detection
// ---------------------------------------------------------------------------
pub fn canny_edge(img: &Array2<u8>, low_thresh: f32, high_thresh: f32) -> Array2<u8> {
    let (h, w) = img.dim();

    // Step a: Gaussian blur (5×5, sigma=1.4)
    let gauss = gaussian_kernel(5, 1.4);
    let blurred = convolve(img, &gauss);

    // Step b: Sobel gradients on blurred image → magnitude + angle
    let (gx, gy) = sobel_gradients(&blurred);
    let mag = magnitude(&gx, &gy);

    // Compute gradient angle in radians, then quantize to 4 directions
    // 0 = horizontal (0°), 1 = diagonal (45°), 2 = vertical (90°), 3 = diagonal (135°)
    let mut direction = Array2::<u8>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let angle = gy[[y, x]].atan2(gx[[y, x]]).to_degrees();
            // Normalize to [0, 180)
            let angle = if angle < 0.0 { angle + 180.0 } else { angle };
            direction[[y, x]] = if (0.0..22.5).contains(&angle) || (157.5..180.0).contains(&angle) {
                0 // horizontal edge → check left/right neighbors
            } else if (22.5..67.5).contains(&angle) {
                1 // 45° → check top-right / bottom-left
            } else if (67.5..112.5).contains(&angle) {
                2 // vertical → check top/bottom
            } else {
                3 // 135° → check top-left / bottom-right
            };
        }
    }

    // Step c: Non-maximum suppression
    let mut nms = Array2::<f32>::zeros((h, w));
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let m = mag[[y, x]];
            let (n1, n2) = match direction[[y, x]] {
                0 => (mag[[y, x - 1]], mag[[y, x + 1]]),       // horizontal
                1 => (mag[[y - 1, x + 1]], mag[[y + 1, x - 1]]), // 45°
                2 => (mag[[y - 1, x]], mag[[y + 1, x]]),        // vertical
                _ => (mag[[y - 1, x - 1]], mag[[y + 1, x + 1]]), // 135°
            };
            if m >= n1 && m >= n2 {
                nms[[y, x]] = m;
            }
        }
    }

    // Step d: Double threshold + hysteresis
    const STRONG: u8 = 255;
    const WEAK: u8 = 128;
    let mut edge_map = Array2::<u8>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let v = nms[[y, x]];
            if v >= high_thresh {
                edge_map[[y, x]] = STRONG;
            } else if v >= low_thresh {
                edge_map[[y, x]] = WEAK;
            }
        }
    }

    // Hysteresis: weak pixels connected to strong become strong
    // Iterate until no more changes
    let mut changed = true;
    while changed {
        changed = false;
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                if edge_map[[y, x]] == WEAK {
                    // Check 8-neighborhood for a strong pixel
                    let has_strong =
                        edge_map[[y - 1, x - 1]] == STRONG ||
                        edge_map[[y - 1, x    ]] == STRONG ||
                        edge_map[[y - 1, x + 1]] == STRONG ||
                        edge_map[[y,     x - 1]] == STRONG ||
                        edge_map[[y,     x + 1]] == STRONG ||
                        edge_map[[y + 1, x - 1]] == STRONG ||
                        edge_map[[y + 1, x    ]] == STRONG ||
                        edge_map[[y + 1, x + 1]] == STRONG;
                    if has_strong {
                        edge_map[[y, x]] = STRONG;
                        changed = true;
                    }
                }
            }
        }
    }

    // Suppress remaining weak pixels
    edge_map.mapv_inplace(|v| if v == STRONG { 255 } else { 0 });
    edge_map
}

// ---------------------------------------------------------------------------
// 10. Laplacian of Gaussian (LoG)
// ---------------------------------------------------------------------------
pub fn laplacian_of_gaussian(img: &Array2<u8>, kernel_size: usize, sigma: f32) -> Array2<u8> {
    let ks = if kernel_size % 2 == 0 { kernel_size + 1 } else { kernel_size };
    let half = (ks / 2) as f32;
    let s2 = sigma * sigma;
    let s4 = s2 * s2;

    let mut kernel = Array2::<f32>::zeros((ks, ks));
    let mut sum = 0.0f32;

    for i in 0..ks {
        for j in 0..ks {
            let x = i as f32 - half;
            let y = j as f32 - half;
            let r2 = x * x + y * y;
            let val = -1.0 / (PI * s4) * (1.0 - r2 / (2.0 * s2)) * (-r2 / (2.0 * s2)).exp();
            kernel[[i, j]] = val;
            sum += val;
        }
    }

    // Normalize kernel to zero-sum (standard for LoG)
    let n = (ks * ks) as f32;
    let mean = sum / n;
    kernel.mapv_inplace(|v| v - mean);

    let result = convolve_f32(img, &kernel);
    // Take absolute value, then clip
    let abs_result = result.mapv(|v| v.abs());
    clip_to_u8(&abs_result)
}

// ---------------------------------------------------------------------------
// 11. Difference of Gaussians (DoG)
// ---------------------------------------------------------------------------
pub fn difference_of_gaussians(img: &Array2<u8>, sigma1: f32, sigma2: f32) -> Array2<u8> {
    let ks1 = ensure_odd((6.0 * sigma1 + 1.0) as usize);
    let ks2 = ensure_odd((6.0 * sigma2 + 1.0) as usize);

    let g1 = gaussian_kernel(ks1, sigma1);
    let g2 = gaussian_kernel(ks2, sigma2);

    let blur1 = convolve_f32(img, &g1);
    let blur2 = convolve_f32(img, &g2);

    let diff = &blur1 - &blur2;
    let abs_diff = diff.mapv(|v| v.abs());

    // Normalize to [0, 255]
    let max_val = abs_diff.iter().cloned().fold(0.0f32, f32::max);
    if max_val == 0.0 {
        return Array2::<u8>::zeros(img.dim());
    }
    let normalized = abs_diff.mapv(|v| v / max_val * 255.0);
    clip_to_u8(&normalized)
}

// ---------------------------------------------------------------------------
// 12. Emboss
// ---------------------------------------------------------------------------
pub fn emboss(img: &Array2<u8>) -> Array2<u8> {
    let kernel = Array2::from_shape_vec(
        (3, 3),
        vec![-2.0, -1.0, 0.0,
             -1.0,  1.0, 1.0,
              0.0,  1.0, 2.0],
    ).unwrap();
    let result = convolve_f32(img, &kernel);
    // Add 128 offset for visualization
    let offset = result.mapv(|v| v + 128.0);
    clip_to_u8(&offset)
}

// ---------------------------------------------------------------------------
// 13. Unsharp Mask
// ---------------------------------------------------------------------------
pub fn unsharp_mask(img: &Array2<u8>, strength: f32, sigma: f32) -> Array2<u8> {
    let ks = ensure_odd((6.0 * sigma + 1.0) as usize);
    let gauss = gaussian_kernel(ks, sigma);
    let blurred = convolve_f32(img, &gauss);

    // Convert original to f32
    let original = img.mapv(|v| v as f32);
    // result = original + strength * (original - blurred)
    let detail = &original - &blurred;
    let result = &original + &(detail * strength);
    clip_to_u8(&result)
}

// ---------------------------------------------------------------------------
// 14. Gabor Filter
// ---------------------------------------------------------------------------
pub fn gabor_filter(img: &Array2<u8>, theta: f32, lambda: f32, sigma: f32) -> Array2<u8> {
    let gamma = 0.5f32;
    let ks = ensure_odd((6.0 * sigma + 1.0) as usize);
    let half = (ks / 2) as f32;

    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let s2 = sigma * sigma;
    let gamma2 = gamma * gamma;

    let mut kernel = Array2::<f32>::zeros((ks, ks));
    for i in 0..ks {
        for j in 0..ks {
            let x = j as f32 - half;
            let y = i as f32 - half;
            let x_prime = x * cos_t + y * sin_t;
            let y_prime = -x * sin_t + y * cos_t;
            let envelope = (-(x_prime * x_prime + gamma2 * y_prime * y_prime) / (2.0 * s2)).exp();
            let carrier = (2.0 * PI * x_prime / lambda).cos();
            kernel[[i, j]] = envelope * carrier;
        }
    }

    let result = convolve_f32(img, &kernel);
    let abs_result = result.mapv(|v| v.abs());

    // Normalize to [0, 255]
    let max_val = abs_result.iter().cloned().fold(0.0f32, f32::max);
    if max_val == 0.0 {
        return Array2::<u8>::zeros(img.dim());
    }
    let normalized = abs_result.mapv(|v| v / max_val * 255.0);
    clip_to_u8(&normalized)
}

// ===========================================================================
// Internal helpers
// ===========================================================================

/// Compute pixel-wise magnitude sqrt(a² + b²).
fn magnitude(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
    let (h, w) = a.dim();
    let mut out = Array2::<f32>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let va = a[[y, x]];
            let vb = b[[y, x]];
            out[[y, x]] = (va * va + vb * vb).sqrt();
        }
    }
    out
}

/// Ensure a kernel size is at least 1 and odd.
fn ensure_odd(size: usize) -> usize {
    let s = if size < 1 { 1 } else { size };
    if s % 2 == 0 { s + 1 } else { s }
}
