use super::convolution::{convolve, gaussian_kernel, pad_edge};
use ndarray::Array2;

/// Mean (box blur) filter via convolution with a uniform kernel.
pub fn mean_filter(img: &Array2<u8>, kernel_size: usize) -> Array2<u8> {
    let k = kernel_size;
    let val = 1.0 / (k * k) as f32;
    let kernel = Array2::from_elem((k, k), val);
    convolve(img, &kernel)
}

/// Median filter using a sliding window approach.
/// Pads the image with edge replication, then for each pixel collects the
/// window values, sorts them, and picks the middle element.
pub fn median_filter(img: &Array2<u8>, kernel_size: usize) -> Array2<u8> {
    let (h, w) = img.dim();
    let pad = kernel_size / 2;
    let padded = pad_edge(img, pad);
    let mut output = Array2::<u8>::zeros((h, w));
    let window_len = kernel_size * kernel_size;
    let mid = window_len / 2;
    let mut values = Vec::with_capacity(window_len);

    for y in 0..h {
        for x in 0..w {
            values.clear();
            for ki in 0..kernel_size {
                for kj in 0..kernel_size {
                    values.push(padded[[y + ki, x + kj]] as u8);
                }
            }
            values.sort_unstable();
            output[[y, x]] = values[mid];
        }
    }

    output
}

/// Mode filter: for each pixel's window, find the most frequent value.
/// Uses the Python-matching approach of iterating over unique values in the
/// entire image and counting occurrences in each window.
pub fn mode_filter(img: &Array2<u8>, kernel_size: usize) -> Array2<u8> {
    let (h, w) = img.dim();
    let pad = kernel_size / 2;
    let padded = pad_edge(img, pad);
    let mut output = Array2::<u8>::zeros((h, w));

    // Find the set of unique values present in the image
    let mut present = [false; 256];
    for &v in img.iter() {
        present[v as usize] = true;
    }
    let unique_vals: Vec<u8> = (0..=255u8).filter(|&v| present[v as usize]).collect();

    // Pre-compute binary indicator maps for each unique value: 1.0 where padded == val
    let padded_h = h + 2 * pad;
    let padded_w = w + 2 * pad;

    // For each unique value, compute the count of that value in each pixel's window
    // using a summed-area-table approach for efficiency
    // Store best_count and best_val per pixel
    let mut best_count = Array2::<u32>::zeros((h, w));
    let mut best_val = Array2::<u8>::zeros((h, w));

    for &val in &unique_vals {
        // Build indicator map for this value
        let mut indicator = Array2::<u32>::zeros((padded_h, padded_w));
        for y in 0..padded_h {
            for x in 0..padded_w {
                if padded[[y, x]] as u8 == val {
                    indicator[[y, x]] = 1;
                }
            }
        }

        // Build summed area table (SAT)
        let mut sat = Array2::<u32>::zeros((padded_h + 1, padded_w + 1));
        for y in 0..padded_h {
            for x in 0..padded_w {
                sat[[y + 1, x + 1]] = indicator[[y, x]]
                    + sat[[y, x + 1]]
                    + sat[[y + 1, x]]
                    - sat[[y, x]];
            }
        }

        // For each output pixel, compute the sum in the window using the SAT
        for y in 0..h {
            for x in 0..w {
                let y1 = y;
                let x1 = x;
                let y2 = y + kernel_size;
                let x2 = x + kernel_size;
                let count = (sat[[y2, x2]] + sat[[y1, x1]]) - (sat[[y1, x2]] + sat[[y2, x1]]);
                if count > best_count[[y, x]]
                    || (count == best_count[[y, x]] && val < best_val[[y, x]])
                {
                    best_count[[y, x]] = count;
                    best_val[[y, x]] = val;
                }
            }
        }
    }

    for y in 0..h {
        for x in 0..w {
            output[[y, x]] = best_val[[y, x]];
        }
    }

    output
}

/// Gaussian filter: generate a Gaussian kernel and apply via convolution.
pub fn gaussian_filter(img: &Array2<u8>, kernel_size: usize, sigma: f32) -> Array2<u8> {
    let kernel = gaussian_kernel(kernel_size, sigma);
    convolve(img, &kernel)
}
