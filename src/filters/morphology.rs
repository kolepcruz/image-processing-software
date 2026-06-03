use super::convolution::pad_edge;
use ndarray::Array2;

/// Erosion: take the minimum value in each sliding window of size `kernel_size`.
pub fn erosion(img: &Array2<u8>, kernel_size: usize) -> Array2<u8> {
    let (h, w) = img.dim();
    let pad = kernel_size / 2;
    let padded = pad_edge(img, pad);
    let mut output = Array2::<u8>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let mut min_val = 255u8;
            for ky in 0..kernel_size {
                for kx in 0..kernel_size {
                    let v = padded[[y + ky, x + kx]] as u8;
                    if v < min_val {
                        min_val = v;
                    }
                }
            }
            output[[y, x]] = min_val;
        }
    }

    output
}

/// Dilation: take the maximum value in each sliding window of size `kernel_size`.
pub fn dilation(img: &Array2<u8>, kernel_size: usize) -> Array2<u8> {
    let (h, w) = img.dim();
    let pad = kernel_size / 2;
    let padded = pad_edge(img, pad);
    let mut output = Array2::<u8>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let mut max_val = 0u8;
            for ky in 0..kernel_size {
                for kx in 0..kernel_size {
                    let v = padded[[y + ky, x + kx]] as u8;
                    if v > max_val {
                        max_val = v;
                    }
                }
            }
            output[[y, x]] = max_val;
        }
    }

    output
}
