use crate::image_utils::{ImageData, rgb_to_gray};
use super::convolution::convolve_f32;
use ndarray::Array2;

/// Character cell dimensions for rendering.
const CHAR_WIDTH: usize = 6;
const CHAR_HEIGHT: usize = 10;

/// Target width in character columns for the ASCII output.
const TARGET_COLS: usize = 150;

/// Gradient magnitude threshold to distinguish edges from flat regions.
const EDGE_THRESHOLD: f32 = 30.0;

/// Brightness ramp characters from dark to light.
const BRIGHTNESS_CHARS: &[char] = &['@', '%', '#', '*', '+', '=', '-', ':', '.', ' '];

/// Get a 6x10 bitmap for a given character. Returns [row][col] with 255 = white, 0 = black.
fn glyph_bitmap(ch: char) -> [[u8; CHAR_WIDTH]; CHAR_HEIGHT] {
    match ch {
        '@' => [
            [0,   255, 255, 255, 255, 0  ],
            [255, 255, 0,   0,   255, 255],
            [255, 0,   255, 255, 0,   255],
            [255, 0,   255, 255, 0,   255],
            [255, 0,   255, 255, 0,   255],
            [255, 0,   255, 0,   0,   255],
            [255, 0,   255, 255, 255, 0  ],
            [255, 255, 0,   0,   0,   255],
            [0,   255, 255, 255, 255, 0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '%' => [
            [255, 255, 0,   0,   0,   255],
            [255, 255, 0,   0,   255, 0  ],
            [0,   0,   0,   255, 0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   255, 0,   0,   0,   0  ],
            [255, 0,   0,   0,   255, 255],
            [0,   0,   0,   255, 255, 0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '#' => [
            [0,   255, 0,   255, 0,   0  ],
            [0,   255, 0,   255, 0,   0  ],
            [255, 255, 255, 255, 255, 255],
            [0,   255, 0,   255, 0,   0  ],
            [0,   255, 0,   255, 0,   0  ],
            [255, 255, 255, 255, 255, 255],
            [0,   255, 0,   255, 0,   0  ],
            [0,   255, 0,   255, 0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '*' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [255, 0,   255, 0,   255, 0  ],
            [0,   255, 255, 255, 0,   0  ],
            [255, 0,   255, 0,   255, 0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '+' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [255, 255, 255, 255, 255, 0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '=' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [255, 255, 255, 255, 255, 0  ],
            [0,   0,   0,   0,   0,   0  ],
            [255, 255, 255, 255, 255, 0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '-' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [255, 255, 255, 255, 255, 0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        ':' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        '.' => [
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
            [0,   0,   255, 255, 0,   0  ],
            [0,   0,   255, 255, 0,   0  ],
            [0,   0,   0,   0,   0,   0  ],
        ],
        ' ' => [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        '|' => [
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
        ],
        '/' => [
            [0,   0,   0,   0,   0,   255],
            [0,   0,   0,   0,   255, 0  ],
            [0,   0,   0,   0,   255, 0  ],
            [0,   0,   0,   255, 0,   0  ],
            [0,   0,   0,   255, 0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   255, 0,   0,   0,   0  ],
            [0,   255, 0,   0,   0,   0  ],
            [255, 0,   0,   0,   0,   0  ],
        ],
        '\\' => [
            [255, 0,   0,   0,   0,   0  ],
            [0,   255, 0,   0,   0,   0  ],
            [0,   255, 0,   0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   255, 0,   0,   0  ],
            [0,   0,   0,   255, 0,   0  ],
            [0,   0,   0,   255, 0,   0  ],
            [0,   0,   0,   0,   255, 0  ],
            [0,   0,   0,   0,   255, 0  ],
            [0,   0,   0,   0,   0,   255],
        ],
        _ => {
            // Fallback: empty
            [[0; CHAR_WIDTH]; CHAR_HEIGHT]
        }
    }
}

/// Downscale a grayscale image using area averaging.
/// Returns a new image of size (new_h, new_w).
fn downscale(img: &Array2<u8>, new_h: usize, new_w: usize) -> Array2<u8> {
    let (h, w) = img.dim();
    let mut out = Array2::<u8>::zeros((new_h, new_w));

    for row in 0..new_h {
        let y_start = row * h / new_h;
        let y_end = ((row + 1) * h / new_h).min(h);
        for col in 0..new_w {
            let x_start = col * w / new_w;
            let x_end = ((col + 1) * w / new_w).min(w);

            let mut sum = 0u32;
            let mut count = 0u32;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    sum += img[[y, x]] as u32;
                    count += 1;
                }
            }
            out[[row, col]] = if count > 0 {
                (sum / count) as u8
            } else {
                0
            };
        }
    }

    out
}

/// Select an edge-direction character based on gradient angle (in degrees, [0, 360)).
///
/// The gradient direction is perpendicular to the edge:
/// - Gradient ~0° or ~180° (horizontal gradient) → edge is vertical → `|`
/// - Gradient ~90° or ~270° (vertical gradient)  → edge is horizontal → `-`
/// - Gradient ~45° or ~225°                       → edge is NW-SE → `\`
/// - Gradient ~135° or ~315°                      → edge is NE-SW → `/`
fn edge_char(angle_deg: f32) -> char {
    // Normalize to [0, 360)
    let a = ((angle_deg % 360.0) + 360.0) % 360.0;

    if a < 22.5 || (a >= 157.5 && a < 202.5) || a >= 337.5 {
        // Gradient horizontal → edge vertical
        '|'
    } else if (a >= 22.5 && a < 67.5) || (a >= 202.5 && a < 247.5) {
        // Gradient ~45°/~225° → edge at 135° (NW-SE)
        '\\'
    } else if (a >= 67.5 && a < 112.5) || (a >= 247.5 && a < 292.5) {
        // Gradient vertical → edge horizontal
        '-'
    } else {
        // (a >= 112.5 && a < 157.5) || (a >= 292.5 && a < 337.5)
        // Gradient ~135°/~315° → edge at 45° (NE-SW)
        '/'
    }
}

/// Select a brightness character based on pixel value [0, 255].
fn brightness_char(pixel_val: u8) -> char {
    let num_chars = BRIGHTNESS_CHARS.len();
    let idx = ((pixel_val as f32) / 255.0 * (num_chars - 1) as f32).round() as usize;
    BRIGHTNESS_CHARS[idx.min(num_chars - 1)]
}

/// Render a character grid to a grayscale image using pre-defined glyph bitmaps.
fn render_to_image(char_grid: &Vec<Vec<char>>, rows: usize, cols: usize) -> Array2<u8> {
    let img_h = rows * CHAR_HEIGHT;
    let img_w = cols * CHAR_WIDTH;
    let mut output = Array2::<u8>::zeros((img_h, img_w));

    for row in 0..rows {
        for col in 0..cols {
            let ch = char_grid[row][col];
            let bitmap = glyph_bitmap(ch);
            let base_y = row * CHAR_HEIGHT;
            let base_x = col * CHAR_WIDTH;

            for gy in 0..CHAR_HEIGHT {
                for gx in 0..CHAR_WIDTH {
                    output[[base_y + gy, base_x + gx]] = bitmap[gy][gx];
                }
            }
        }
    }

    output
}

/// Edge-aware ASCII art generator.
///
/// Unlike naive brightness-only mapping, this uses Sobel edge detection and
/// gradient direction to select structurally appropriate characters (`|`, `-`,
/// `/`, `\`) for edges, falling back to a brightness ramp for flat regions.
pub fn ascii_art(img: &ImageData) -> ImageData {
    // 1. Convert to grayscale
    let gray = match img {
        ImageData::Gray(g) => g.clone(),
        ImageData::Rgb(rgb) => rgb_to_gray(rgb),
    };

    let (h, w) = gray.dim();
    if h == 0 || w == 0 {
        return ImageData::Gray(gray);
    }

    // 2. Compute target dimensions maintaining aspect ratio * 0.5
    let aspect = h as f32 / w as f32;
    let new_w = TARGET_COLS;
    let new_h = ((new_w as f32) * aspect * 0.5).round().max(1.0) as usize;

    // Downscale using area averaging
    let small = downscale(&gray, new_h, new_w);

    // 3. Sobel X and Y kernels
    let sobel_x = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
    )
    .unwrap();

    let sobel_y = Array2::from_shape_vec(
        (3, 3),
        vec![-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0],
    )
    .unwrap();

    let gx = convolve_f32(&small, &sobel_x);
    let gy = convolve_f32(&small, &sobel_y);

    // 4 & 5. Compute magnitude and angle for each pixel
    let mut magnitude = Array2::<f32>::zeros((new_h, new_w));
    let mut angle = Array2::<f32>::zeros((new_h, new_w));

    for y in 0..new_h {
        for x in 0..new_w {
            let vx = gx[[y, x]];
            let vy = gy[[y, x]];
            magnitude[[y, x]] = (vx * vx + vy * vy).sqrt();
            // atan2 returns radians in [-π, π], convert to degrees [0, 360)
            let deg = vy.atan2(vx).to_degrees();
            angle[[y, x]] = if deg < 0.0 { deg + 360.0 } else { deg };
        }
    }

    // 6 & 7. Build character grid
    let mut char_grid = vec![vec![' '; new_w]; new_h];

    for y in 0..new_h {
        for x in 0..new_w {
            if magnitude[[y, x]] >= EDGE_THRESHOLD {
                // Edge pixel: select character by gradient direction
                char_grid[y][x] = edge_char(angle[[y, x]]);
            } else {
                // Flat region: select character by brightness
                char_grid[y][x] = brightness_char(small[[y, x]]);
            }
        }
    }

    // 8. Render to image
    let output = render_to_image(&char_grid, new_h, new_w);

    // 9. Return grayscale result
    ImageData::Gray(output)
}
