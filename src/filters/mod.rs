pub mod convolution;
pub mod color;
pub mod lowpass;
pub mod highpass;
pub mod morphology;
pub mod logical;
pub mod ascii;

/// All available filter identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    // Color & Transform
    RgbToGray,
    KeepRed,
    KeepGreen,
    KeepBlue,
    Binarize,
    GammaCorrection,
    HistogramEqualization,
    // Low Pass / Smoothing
    MeanFilter,
    MedianFilter,
    ModeFilter,
    GaussianFilter,
    // High Pass / Edge (existing)
    Laplacian,
    Sharpen,
    SobelEdge,
    PrewittEdge,
    HighPass,
    HighBoost,
    // High Pass / Edge (new)
    ScharrEdge,
    RobertsCross,
    CannyEdge,
    LaplacianOfGaussian,
    DifferenceOfGaussians,
    Emboss,
    UnsharpMask,
    GaborFilter,
    // Morphological
    Erosion,
    Dilation,
    // Advanced
    LogicalAnd,
    AsciiArt,
}

/// Filter categories for the UI dropdown.
pub struct FilterCategory {
    pub name: &'static str,
    pub filters: &'static [(FilterType, &'static str)],
}

pub const FILTER_CATEGORIES: &[FilterCategory] = &[
    FilterCategory {
        name: "Color & Transform",
        filters: &[
            (FilterType::RgbToGray, "RGB to Grayscale"),
            (FilterType::KeepRed, "Keep Red Channel"),
            (FilterType::KeepGreen, "Keep Green Channel"),
            (FilterType::KeepBlue, "Keep Blue Channel"),
            (FilterType::Binarize, "Binarization"),
            (FilterType::GammaCorrection, "Gamma Correction"),
            (FilterType::HistogramEqualization, "Histogram Equalization"),
        ],
    },
    FilterCategory {
        name: "Low Pass / Smoothing",
        filters: &[
            (FilterType::MeanFilter, "Mean Filter"),
            (FilterType::MedianFilter, "Median Filter"),
            (FilterType::ModeFilter, "Mode Filter"),
            (FilterType::GaussianFilter, "Gaussian Filter"),
        ],
    },
    FilterCategory {
        name: "High Pass / Edge",
        filters: &[
            (FilterType::Laplacian, "Laplacian (Edge)"),
            (FilterType::Sharpen, "Sharpen Filter"),
            (FilterType::SobelEdge, "Sobel Edge Detect"),
            (FilterType::PrewittEdge, "Prewitt Edge Detect"),
            (FilterType::HighPass, "Standard High Pass"),
            (FilterType::HighBoost, "High Boost Filter"),
            (FilterType::ScharrEdge, "Scharr Edge Detect"),
            (FilterType::RobertsCross, "Roberts Cross Edge"),
            (FilterType::CannyEdge, "Canny Edge Detect"),
            (FilterType::LaplacianOfGaussian, "Laplacian of Gaussian"),
            (FilterType::DifferenceOfGaussians, "Difference of Gaussians"),
            (FilterType::Emboss, "Emboss"),
            (FilterType::UnsharpMask, "Unsharp Mask"),
            (FilterType::GaborFilter, "Gabor Filter"),
        ],
    },
    FilterCategory {
        name: "Morphological",
        filters: &[
            (FilterType::Erosion, "Erosion"),
            (FilterType::Dilation, "Dilation"),
        ],
    },
    FilterCategory {
        name: "Advanced",
        filters: &[
            (FilterType::LogicalAnd, "Logical AND (Mask)"),
            (FilterType::AsciiArt, "ASCII Art Generator"),
        ],
    },
];

/// Parameters for filter execution.
#[derive(Debug, Clone)]
pub struct FilterParams {
    pub kernel_size: usize,
    pub sigma: f32,
    pub gamma: f32,
    pub boost_a: f32,
    pub threshold: u8,
    pub canny_low: f32,
    pub canny_high: f32,
    pub dog_sigma1: f32,
    pub dog_sigma2: f32,
    pub unsharp_strength: f32,
    pub unsharp_sigma: f32,
    pub gabor_theta: f32,
    pub gabor_lambda: f32,
    pub gabor_sigma: f32,
    pub mirror: bool,
    pub rotate_k: usize,
}

impl Default for FilterParams {
    fn default() -> Self {
        Self {
            kernel_size: 3,
            sigma: 1.0,
            gamma: 1.0,
            boost_a: 1.2,
            threshold: 127,
            canny_low: 50.0,
            canny_high: 150.0,
            dog_sigma1: 1.0,
            dog_sigma2: 2.0,
            unsharp_strength: 1.5,
            unsharp_sigma: 1.0,
            gabor_theta: 0.0,
            gabor_lambda: 10.0,
            gabor_sigma: 4.0,
            mirror: false,
            rotate_k: 0,
        }
    }
}
