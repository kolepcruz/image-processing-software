use ndarray::Array2;

/// Bitwise AND of two images. If dimensions differ, the smaller image is
/// zero-padded on the bottom and right to match the larger one (matching
/// Python/NumPy broadcast-with-zeros behavior).
pub fn logical_and(img1: &Array2<u8>, img2: &Array2<u8>) -> Array2<u8> {
    let (h1, w1) = img1.dim();
    let (h2, w2) = img2.dim();
    let out_h = h1.max(h2);
    let out_w = w1.max(w2);

    // Zero-pad both images to the output dimensions
    let pad = |img: &Array2<u8>, h: usize, w: usize| -> Array2<u8> {
        if h == out_h && w == out_w {
            img.clone()
        } else {
            let mut padded = Array2::<u8>::zeros((out_h, out_w));
            for y in 0..h {
                for x in 0..w {
                    padded[[y, x]] = img[[y, x]];
                }
            }
            padded
        }
    };

    let a = pad(img1, h1, w1);
    let b = pad(img2, h2, w2);

    let mut output = Array2::<u8>::zeros((out_h, out_w));
    for y in 0..out_h {
        for x in 0..out_w {
            output[[y, x]] = a[[y, x]] & b[[y, x]];
        }
    }

    output
}
