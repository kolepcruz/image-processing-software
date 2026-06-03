use ndarray::Array2;

/// Pad a 2D array with edge replication (matching numpy's mode='edge').
pub fn pad_edge(img: &Array2<u8>, pad: usize) -> Array2<f32> {
    let (h, w) = img.dim();
    let new_h = h + 2 * pad;
    let new_w = w + 2 * pad;
    let mut out = Array2::<f32>::zeros((new_h, new_w));

    // Copy original
    for y in 0..h {
        for x in 0..w {
            out[[y + pad, x + pad]] = img[[y, x]] as f32;
        }
    }

    // Pad top and bottom edges
    for y in 0..pad {
        for x in 0..w {
            out[[y, x + pad]] = img[[0, x]] as f32;
            out[[new_h - 1 - y, x + pad]] = img[[h - 1, x]] as f32;
        }
    }

    // Pad left and right edges
    for y in 0..new_h {
        // let src_y = y.saturating_sub(pad).min(h - 1);
        for x in 0..pad {
            out[[y, x]] = out[[y, pad]];
            out[[y, new_w - 1 - x]] = out[[y, pad + w - 1]];
        }
    }

    out
}

/// Apply a 2D convolution with a given kernel on a single-channel u8 image.
/// Returns f32 result (not clipped — caller decides).
pub fn convolve_f32(img: &Array2<u8>, kernel: &Array2<f32>) -> Array2<f32> {
    let ks = kernel.dim().0;
    let pad = ks / 2;
    let padded = pad_edge(img, pad);
    let (h, w) = img.dim();
    let mut output = Array2::<f32>::zeros((h, w));

    for ki in 0..ks {
        for kj in 0..ks {
            let kval = kernel[[ki, kj]];
            if kval == 0.0 {
                continue;
            }
            for y in 0..h {
                for x in 0..w {
                    output[[y, x]] += padded[[y + ki, x + kj]] * kval;
                }
            }
        }
    }

    output
}

/// Apply a 2D convolution and return a clipped u8 result.
pub fn convolve(img: &Array2<u8>, kernel: &Array2<f32>) -> Array2<u8> {
    let result = convolve_f32(img, kernel);
    clip_to_u8(&result)
}

/// Clip an f32 array to [0, 255] and cast to u8.
pub fn clip_to_u8(arr: &Array2<f32>) -> Array2<u8> {
    arr.mapv(|v| v.max(0.0).min(255.0).round() as u8)
}

/// Generate a 2D Gaussian kernel of given size and sigma.
pub fn gaussian_kernel(size: usize, sigma: f32) -> Array2<f32> {
    let mut kernel = Array2::<f32>::zeros((size, size));
    let center = (size / 2) as f32;
    let mut sum = 0.0f32;

    for i in 0..size {
        for j in 0..size {
            let x = i as f32 - center;
            let y = j as f32 - center;
            let val = (-(x * x + y * y) / (2.0 * sigma * sigma)).exp();
            kernel[[i, j]] = val;
            sum += val;
        }
    }

    kernel /= sum;
    kernel
}
