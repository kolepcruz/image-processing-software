use eframe::egui;
use std::sync::{Arc, Mutex};

use crate::filters::{self, FilterType, FilterParams, FILTER_CATEGORIES};
use crate::histogram;
use crate::image_utils::{self, ImageData, apply_per_channel};

/// Holds the result of a background filter computation.
struct FilterResult {
    image: Option<ImageData>,
    error: Option<String>,
    progress: f32,
    done: bool,
}

pub struct ImageApp {
    // Image state
    original: Option<ImageData>,
    mask: Option<ndarray::Array2<u8>>,
    processed: Option<ImageData>,

    // Textures for display
    original_texture: Option<egui::TextureHandle>,
    mask_texture: Option<egui::TextureHandle>,
    processed_texture: Option<egui::TextureHandle>,

    // Histograms
    original_hist: Option<[u32; 256]>,
    processed_hist: Option<[u32; 256]>,

    // UI state
    selected_category: usize,
    selected_filter: usize,
    params: FilterParams,

    // File info
    original_path: Option<String>,

    // Background processing
    filter_result: Arc<Mutex<FilterResult>>,
    is_processing: bool,

    // Status message
    status_msg: String,
}

impl ImageApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Set dark theme with accent color
        let mut visuals = egui::Visuals::dark();
        visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(30, 30, 30);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(51, 51, 51);
        visuals.panel_fill = egui::Color32::from_rgb(34, 34, 34);
        visuals.window_fill = egui::Color32::from_rgb(34, 34, 34);
        visuals.extreme_bg_color = egui::Color32::from_rgb(30, 30, 30);
        cc.egui_ctx.set_visuals(visuals);

        // Load a custom font if available, otherwise use default
        let fonts = egui::FontDefinitions::default();
        cc.egui_ctx.set_fonts(fonts);

        Self {
            original: None,
            mask: None,
            processed: None,
            original_texture: None,
            mask_texture: None,
            processed_texture: None,
            original_hist: None,
            processed_hist: None,
            selected_category: 0,
            selected_filter: 0,
            params: FilterParams::default(),
            original_path: None,
            filter_result: Arc::new(Mutex::new(FilterResult {
                image: None,
                error: None,
                progress: 0.0,
                done: false,
            })),
            is_processing: false,
            status_msg: "Drag & drop an image or click 'Load Image' to begin.".to_string(),
        }
    }

    fn load_image_from_path(&mut self, path: &str, ctx: &egui::Context) {
        match image_utils::load_image(path) {
            Ok(img) => {
                self.original_hist = Some(img.histogram());
                self.original_texture = Some(self.create_texture(ctx, &img, "original"));
                self.processed = Some(img.clone());
                self.processed_hist = self.original_hist;
                self.processed_texture = Some(self.create_texture(ctx, &img, "processed"));
                self.original = Some(img);
                self.original_path = Some(path.to_string());
                let fname = std::path::Path::new(path)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let w = self.original.as_ref().unwrap().width();
                let h = self.original.as_ref().unwrap().height();
                self.status_msg = format!("File: {} | {}×{} px | {} pixels", fname, w, h, w * h);
            }
            Err(e) => {
                self.status_msg = format!("Failed to load image: {}", e);
            }
        }
    }

    fn load_mask_from_path(&mut self, path: &str, ctx: &egui::Context) {
        match image_utils::load_image_gray(path) {
            Ok(gray) => {
                let mask_img = ImageData::Gray(gray.clone());
                self.mask_texture = Some(self.create_texture(ctx, &mask_img, "mask"));
                self.mask = Some(gray);
                self.status_msg = format!("Mask loaded: {}", 
                    std::path::Path::new(path).file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default());
            }
            Err(e) => {
                self.status_msg = format!("Failed to load mask: {}", e);
            }
        }
    }

    fn create_texture(&self, ctx: &egui::Context, img: &ImageData, name: &str) -> egui::TextureHandle {
        let rgba = img.to_rgba_vec();
        let w = img.width();
        let h = img.height();
        let color_image = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
        ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR)
    }

    fn get_current_filter_type(&self) -> Option<FilterType> {
        FILTER_CATEGORIES
            .get(self.selected_category)
            .and_then(|cat| cat.filters.get(self.selected_filter))
            .map(|(ft, _)| *ft)
    }

    fn run_filter(&mut self, ctx: &egui::Context) {
        let img = match &self.original {
            Some(img) => img.clone(),
            None => return,
        };

        let filter_type = match self.get_current_filter_type() {
            Some(ft) => ft,
            None => return,
        };

        if filter_type == FilterType::LogicalAnd && self.mask.is_none() {
            self.status_msg = "Please load a mask image first for Logical AND.".to_string();
            return;
        }

        let params = self.params.clone();
        let mask = self.mask.clone();
        let result = Arc::clone(&self.filter_result);
        let ctx_clone = ctx.clone();

        // Reset result
        {
            let mut r = result.lock().unwrap();
            r.image = None;
            r.error = None;
            r.progress = 0.0;
            r.done = false;
        }

        self.is_processing = true;
        self.status_msg = "Processing...".to_string();

        std::thread::spawn(move || {
            let output = apply_filter(&img, filter_type, &params, mask.as_ref());

            let mut r = result.lock().unwrap();
            match output {
                Ok(out) => {
                    // Apply post-transforms
                    let mut final_img = out;
                    if params.mirror {
                        final_img = final_img.flip_horizontal();
                    }
                    if params.rotate_k > 0 {
                        final_img = final_img.rotate90(params.rotate_k);
                    }
                    r.image = Some(final_img);
                }
                Err(e) => {
                    r.error = Some(e);
                }
            }
            r.done = true;
            r.progress = 1.0;
            ctx_clone.request_repaint();
        });
    }

    fn check_filter_result(&mut self, ctx: &egui::Context) {
        if !self.is_processing {
            return;
        }

        let result = self.filter_result.lock().unwrap();
        if !result.done {
            return;
        }

        if let Some(ref err) = result.error {
            self.status_msg = format!("Error: {}", err);
        } else if let Some(ref img) = result.image {
            self.processed = Some(img.clone());
            self.processed_hist = Some(img.histogram());
            self.processed_texture = Some(self.create_texture(ctx, img, "processed_result"));
            let w = img.width();
            let h = img.height();
            if let Some(ref path) = self.original_path {
                let fname = std::path::Path::new(path)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                self.status_msg = format!("File: {} | {}×{} px | {} pixels | Filter applied ✓", fname, w, h, w * h);
            }
        }

        self.is_processing = false;
    }

    fn needs_kernel_size(&self, ft: FilterType) -> bool {
        matches!(ft, 
            FilterType::MeanFilter | FilterType::MedianFilter | FilterType::ModeFilter |
            FilterType::GaussianFilter | FilterType::Erosion | FilterType::Dilation |
            FilterType::LaplacianOfGaussian)
    }

    fn needs_sigma(&self, ft: FilterType) -> bool {
        matches!(ft, FilterType::GaussianFilter | FilterType::LaplacianOfGaussian)
    }

    fn needs_gamma(&self, ft: FilterType) -> bool {
        ft == FilterType::GammaCorrection
    }

    fn needs_boost_a(&self, ft: FilterType) -> bool {
        ft == FilterType::HighBoost
    }

    fn needs_threshold(&self, ft: FilterType) -> bool {
        ft == FilterType::Binarize
    }

    fn needs_canny_params(&self, ft: FilterType) -> bool {
        ft == FilterType::CannyEdge
    }

    fn needs_dog_params(&self, ft: FilterType) -> bool {
        ft == FilterType::DifferenceOfGaussians
    }

    fn needs_unsharp_params(&self, ft: FilterType) -> bool {
        ft == FilterType::UnsharpMask
    }

    fn needs_gabor_params(&self, ft: FilterType) -> bool {
        ft == FilterType::GaborFilter
    }

    fn copy_to_clipboard(&mut self, img: &ImageData) {
        let rgba = img.to_rgba_vec();
        let img_data = arboard::ImageData {
            width: img.width(),
            height: img.height(),
            bytes: std::borrow::Cow::Owned(rgba),
        };
        if let Ok(mut clipboard) = arboard::Clipboard::new() {
            if clipboard.set_image(img_data).is_ok() {
                self.status_msg = "Image copied to clipboard ✓".to_string();
            } else {
                self.status_msg = "Failed to copy image to clipboard".to_string();
            }
        } else {
            self.status_msg = "Failed to access clipboard".to_string();
        }
    }
}

impl eframe::App for ImageApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Check for completed filter
        self.check_filter_result(ctx);

        // Global Paste (Ctrl+V)
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::V)) {
            if let Ok(mut clipboard) = arboard::Clipboard::new() {
                if let Ok(img_data) = clipboard.get_image() {
                    let w = img_data.width;
                    let h = img_data.height;
                    let raw = img_data.bytes.into_owned();
                    // Convert RGBA to RGB
                    let mut rgb_vec = Vec::with_capacity(w * h * 3);
                    for chunk in raw.chunks_exact(4) {
                        rgb_vec.push(chunk[0]);
                        rgb_vec.push(chunk[1]);
                        rgb_vec.push(chunk[2]);
                    }
                    if let Ok(arr) = ndarray::Array3::from_shape_vec((h, w, 3), rgb_vec) {
                        let img = crate::image_utils::ImageData::Rgb(arr);
                        self.original_hist = Some(img.histogram());
                        self.original_texture = Some(self.create_texture(ctx, &img, "original"));
                        self.processed = Some(img.clone());
                        self.processed_hist = self.original_hist;
                        self.processed_texture = Some(self.create_texture(ctx, &img, "processed"));
                        self.original = Some(img);
                        self.original_path = None;
                        self.status_msg = format!("Pasted image from clipboard | {}×{} px", w, h);
                    }
                }
            }
        }

        let mut copy_original = false;
        let mut copy_processed = false;

        // Handle dropped files
        let dropped_files: Vec<egui::DroppedFile> = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(file) = dropped_files.first() {
            if let Some(path) = &file.path {
                let path_str = path.to_string_lossy().to_string();
                // If we already have an original, load as mask; otherwise load as original
                if self.original.is_some() && self.mask.is_none() {
                    // Second drop = mask
                    self.load_mask_from_path(&path_str, ctx);
                } else {
                    self.load_image_from_path(&path_str, ctx);
                }
            }
        }

        // Top panel: status bar
        egui::TopBottomPanel::top("status_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&self.status_msg)
                        .size(14.0)
                        .color(egui::Color32::from_rgb(170, 170, 170)),
                );
            });
            ui.add_space(4.0);
        });

        // Left panel: controls
        egui::SidePanel::left("controls_panel")
            .min_width(280.0)
            .max_width(320.0)
            .show(ctx, |ui| {
                ui.add_space(10.0);
                ui.heading(
                    egui::RichText::new("🎨 Filter Controls")
                        .size(18.0)
                        .color(egui::Color32::from_rgb(79, 195, 247)),
                );
                ui.separator();
                ui.add_space(8.0);

                // Load buttons
                ui.horizontal(|ui| {
                    if ui.add_sized([120.0, 30.0], egui::Button::new("📂 Load Image")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["bmp", "png", "jpg", "jpeg", "tiff", "webp"])
                            .pick_file()
                        {
                            let path_str = path.to_string_lossy().to_string();
                            self.load_image_from_path(&path_str, ctx);
                        }
                    }
                    if ui.add_sized([120.0, 30.0], egui::Button::new("🎭 Load Mask")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["bmp", "png", "jpg", "jpeg", "tiff", "webp"])
                            .pick_file()
                        {
                            let path_str = path.to_string_lossy().to_string();
                            self.load_mask_from_path(&path_str, ctx);
                        }
                    }
                });

                ui.add_space(12.0);

                // Category selection
                ui.label(egui::RichText::new("Category:").color(egui::Color32::from_rgb(79, 195, 247)));
                let cat_names: Vec<&str> = FILTER_CATEGORIES.iter().map(|c| c.name).collect();
                let prev_cat = self.selected_category;
                egui::ComboBox::from_id_salt("category_combo")
                    .width(250.0)
                    .selected_text(*cat_names.get(self.selected_category).unwrap_or(&""))
                    .show_ui(ui, |ui| {
                        for (i, name) in cat_names.iter().enumerate() {
                            ui.selectable_value(&mut self.selected_category, i, *name);
                        }
                    });
                if prev_cat != self.selected_category {
                    self.selected_filter = 0;
                }

                ui.add_space(6.0);

                // Filter selection
                ui.label(egui::RichText::new("Filter:").color(egui::Color32::from_rgb(79, 195, 247)));
                if let Some(cat) = FILTER_CATEGORIES.get(self.selected_category) {
                    let filter_names: Vec<&str> = cat.filters.iter().map(|(_, n)| *n).collect();
                    let selected_name = filter_names.get(self.selected_filter).unwrap_or(&"");
                    egui::ComboBox::from_id_salt("filter_combo")
                        .width(250.0)
                        .selected_text(*selected_name)
                        .show_ui(ui, |ui| {
                            for (i, name) in filter_names.iter().enumerate() {
                                ui.selectable_value(&mut self.selected_filter, i, *name);
                            }
                        });
                }

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);

                // Parameter controls (shown/hidden based on filter type)
                ui.label(
                    egui::RichText::new("⚙ Parameters")
                        .size(16.0)
                        .color(egui::Color32::from_rgb(79, 195, 247)),
                );
                ui.add_space(4.0);

                if let Some(ft) = self.get_current_filter_type() {
                    if self.needs_kernel_size(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Kernel Size:");
                            let mut ks = self.params.kernel_size as i32;
                            if ui.add(egui::DragValue::new(&mut ks).range(3..=15).speed(2)).changed() {
                                // Ensure odd
                                if ks % 2 == 0 {
                                    ks += 1;
                                }
                                self.params.kernel_size = ks.max(3) as usize;
                            }
                        });
                    }

                    if self.needs_sigma(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Sigma:");
                            ui.add(egui::DragValue::new(&mut self.params.sigma).range(0.1..=10.0).speed(0.1));
                        });
                    }

                    if self.needs_gamma(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Gamma:");
                            ui.add(egui::DragValue::new(&mut self.params.gamma).range(0.1..=5.0).speed(0.1));
                        });
                    }

                    if self.needs_boost_a(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Boost A:");
                            ui.add(egui::DragValue::new(&mut self.params.boost_a).range(1.0..=5.0).speed(0.1));
                        });
                    }

                    if self.needs_threshold(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Threshold:");
                            ui.add(egui::Slider::new(&mut self.params.threshold, 0..=255));
                        });
                    }

                    if self.needs_canny_params(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Low Threshold:");
                            ui.add(egui::DragValue::new(&mut self.params.canny_low).range(0.0..=255.0).speed(1.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("High Threshold:");
                            ui.add(egui::DragValue::new(&mut self.params.canny_high).range(0.0..=255.0).speed(1.0));
                        });
                    }

                    if self.needs_dog_params(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Sigma 1:");
                            ui.add(egui::DragValue::new(&mut self.params.dog_sigma1).range(0.1..=10.0).speed(0.1));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Sigma 2:");
                            ui.add(egui::DragValue::new(&mut self.params.dog_sigma2).range(0.1..=10.0).speed(0.1));
                        });
                    }

                    if self.needs_unsharp_params(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Strength:");
                            ui.add(egui::DragValue::new(&mut self.params.unsharp_strength).range(0.1..=5.0).speed(0.1));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Sigma:");
                            ui.add(egui::DragValue::new(&mut self.params.unsharp_sigma).range(0.1..=10.0).speed(0.1));
                        });
                    }

                    if self.needs_gabor_params(ft) {
                        ui.horizontal(|ui| {
                            ui.label("Theta (°):");
                            ui.add(egui::DragValue::new(&mut self.params.gabor_theta).range(0.0..=180.0).speed(1.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Lambda:");
                            ui.add(egui::DragValue::new(&mut self.params.gabor_lambda).range(2.0..=50.0).speed(0.5));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Sigma:");
                            ui.add(egui::DragValue::new(&mut self.params.gabor_sigma).range(0.5..=20.0).speed(0.5));
                        });
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);

                // Transform controls
                ui.label(
                    egui::RichText::new("🔄 Transforms")
                        .size(16.0)
                        .color(egui::Color32::from_rgb(79, 195, 247)),
                );
                ui.add_space(4.0);
                ui.checkbox(&mut self.params.mirror, "Mirror Horizontally");

                ui.horizontal(|ui| {
                    ui.label("Rotation:");
                    let rot_labels = ["0°", "90°", "180°", "270°"];
                    egui::ComboBox::from_id_salt("rotation_combo")
                        .selected_text(rot_labels[self.params.rotate_k % 4])
                        .show_ui(ui, |ui| {
                            for (i, label) in rot_labels.iter().enumerate() {
                                ui.selectable_value(&mut self.params.rotate_k, i, *label);
                            }
                        });
                });

                ui.add_space(16.0);

                // Apply button
                let btn_enabled = self.original.is_some() && !self.is_processing;
                let btn_text = if self.is_processing { "⏳ Processing..." } else { "▶ Run Filter" };
                let btn = egui::Button::new(
                    egui::RichText::new(btn_text).size(16.0).strong(),
                )
                .min_size(egui::vec2(250.0, 40.0));

                let response = ui.add_enabled(btn_enabled, btn);
                if response.clicked() {
                    self.run_filter(ctx);
                }

                // Processing indicator
                if self.is_processing {
                    ui.add_space(8.0);
                    ui.spinner();
                }
            });

        // Central panel: images + histograms
        egui::CentralPanel::default().show(ctx, |ui| {
            // Top section: images
            let available = ui.available_size();
            let image_height = available.y * 0.6;

            ui.allocate_ui(egui::vec2(available.x, image_height), |ui| {
                ui.horizontal(|ui| {
                    let panel_width = (ui.available_width() - 20.0) / 3.0;

                    // Original image
                    ui.vertical(|ui| {
                        ui.set_width(panel_width);
                        ui.label(
                            egui::RichText::new("Original Image")
                                .size(14.0)
                                .strong()
                                .color(egui::Color32::from_rgb(79, 195, 247)),
                        );
                        let frame = egui::Frame::NONE
                            .inner_margin(4.0)
                            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(68, 68, 68)))
                            .corner_radius(8.0)
                            .fill(egui::Color32::from_rgb(30, 30, 30));
                        frame.show(ui, |ui| {
                            let size = egui::vec2(panel_width - 12.0, image_height - 40.0);
                            if let Some(tex) = &self.original_texture {
                                let tex_size = tex.size_vec2();
                                let scale = (size.x / tex_size.x).min(size.y / tex_size.y);
                                let display_size = egui::vec2(tex_size.x * scale, tex_size.y * scale);
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        let resp = ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
                                        if resp.hovered() && ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::C)) {
                                            copy_original = true;
                                        }
                                        resp.on_hover_text("Hover and press Ctrl+C to copy original image");
                                    });
                                });
                            } else {
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        ui.label(
                                            egui::RichText::new("Drop Original\nImage Here")
                                                .size(14.0)
                                                .color(egui::Color32::from_rgb(120, 120, 120)),
                                        );
                                    });
                                });
                            }
                        });
                    });

                    ui.add_space(5.0);

                    // Mask image
                    ui.vertical(|ui| {
                        ui.set_width(panel_width);
                        ui.label(
                            egui::RichText::new("Mask Image (Optional)")
                                .size(14.0)
                                .strong()
                                .color(egui::Color32::from_rgb(79, 195, 247)),
                        );
                        let frame = egui::Frame::NONE
                            .inner_margin(4.0)
                            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(68, 68, 68)))
                            .corner_radius(8.0)
                            .fill(egui::Color32::from_rgb(30, 30, 30));
                        frame.show(ui, |ui| {
                            let size = egui::vec2(panel_width - 12.0, image_height - 40.0);
                            if let Some(tex) = &self.mask_texture {
                                let tex_size = tex.size_vec2();
                                let scale = (size.x / tex_size.x).min(size.y / tex_size.y);
                                let display_size = egui::vec2(tex_size.x * scale, tex_size.y * scale);
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
                                    });
                                });
                            } else {
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        ui.label(
                                            egui::RichText::new("Drop Mask\nImage Here")
                                                .size(14.0)
                                                .color(egui::Color32::from_rgb(120, 120, 120)),
                                        );
                                    });
                                });
                            }
                        });
                    });

                    ui.add_space(5.0);

                    // Processed image
                    ui.vertical(|ui| {
                        ui.set_width(panel_width);
                        ui.label(
                            egui::RichText::new("Transformed Image")
                                .size(14.0)
                                .strong()
                                .color(egui::Color32::from_rgb(79, 195, 247)),
                        );
                        let border_color = if self.processed.is_some() {
                            egui::Color32::from_rgb(79, 195, 247)
                        } else {
                            egui::Color32::from_rgb(68, 68, 68)
                        };
                        let frame = egui::Frame::NONE
                            .inner_margin(4.0)
                            .stroke(egui::Stroke::new(1.0, border_color))
                            .corner_radius(8.0)
                            .fill(egui::Color32::from_rgb(30, 30, 30));
                        frame.show(ui, |ui| {
                            let size = egui::vec2(panel_width - 12.0, image_height - 40.0);
                            if let Some(tex) = &self.processed_texture {
                                let tex_size = tex.size_vec2();
                                let scale = (size.x / tex_size.x).min(size.y / tex_size.y);
                                let display_size = egui::vec2(tex_size.x * scale, tex_size.y * scale);
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        let resp = ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
                                        if resp.hovered() && ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::C)) {
                                            copy_processed = true;
                                        }
                                        resp.on_hover_text("Hover and press Ctrl+C to copy transformed image");
                                    });
                                });
                            } else {
                                ui.allocate_ui(size, |ui| {
                                    ui.centered_and_justified(|ui| {
                                        ui.label(
                                            egui::RichText::new("No Transformation")
                                                .size(14.0)
                                                .color(egui::Color32::from_rgb(120, 120, 120)),
                                        );
                                    });
                                });
                            }
                        });
                    });
                });
            });

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);

            // Bottom section: histograms
            ui.horizontal(|ui| {
                let hist_width = (ui.available_width() - 20.0) / 2.0;

                ui.vertical(|ui| {
                    ui.set_width(hist_width);
                    ui.label(
                        egui::RichText::new("📊 Original Histogram")
                            .size(13.0)
                            .color(egui::Color32::from_rgb(79, 195, 247)),
                    );
                    if let Some(ref hist) = self.original_hist {
                        histogram::draw_histogram(ui, hist, "Original", "hist_original");
                    } else {
                        ui.label("No image loaded");
                    }
                });

                ui.add_space(10.0);

                ui.vertical(|ui| {
                    ui.set_width(hist_width);
                    ui.label(
                        egui::RichText::new("📊 Transformed Histogram")
                            .size(13.0)
                            .color(egui::Color32::from_rgb(79, 195, 247)),
                    );
                    if let Some(ref hist) = self.processed_hist {
                        histogram::draw_histogram(ui, hist, "Transformed", "hist_processed");
                    } else {
                        ui.label("No transformation applied");
                    }
                });
            });
        });

        if copy_original {
            if let Some(orig) = self.original.clone() {
                self.copy_to_clipboard(&orig);
            }
        }
        if copy_processed {
            if let Some(proc) = self.processed.clone() {
                self.copy_to_clipboard(&proc);
            }
        }
    }
}

/// Apply a filter to an ImageData. This runs in a background thread.
fn apply_filter(
    img: &ImageData,
    ft: FilterType,
    params: &FilterParams,
    mask: Option<&ndarray::Array2<u8>>,
) -> Result<ImageData, String> {
    match ft {
        FilterType::RgbToGray => Ok(filters::color::rgb_to_grayscale(img)),
        FilterType::KeepRed => Ok(filters::color::keep_single_color(img, 0)),
        FilterType::KeepGreen => Ok(filters::color::keep_single_color(img, 1)),
        FilterType::KeepBlue => Ok(filters::color::keep_single_color(img, 2)),
        FilterType::Binarize => Ok(filters::color::binarize(img, params.threshold)),
        FilterType::GammaCorrection => Ok(filters::color::gamma_correction(img, params.gamma)),
        FilterType::HistogramEqualization => Ok(filters::color::histogram_equalization(img)),

        FilterType::MeanFilter => Ok(apply_per_channel(img, |ch| {
            filters::lowpass::mean_filter(ch, params.kernel_size)
        })),
        FilterType::MedianFilter => Ok(apply_per_channel(img, |ch| {
            filters::lowpass::median_filter(ch, params.kernel_size)
        })),
        FilterType::ModeFilter => Ok(apply_per_channel(img, |ch| {
            filters::lowpass::mode_filter(ch, params.kernel_size)
        })),
        FilterType::GaussianFilter => Ok(apply_per_channel(img, |ch| {
            filters::lowpass::gaussian_filter(ch, params.kernel_size, params.sigma)
        })),

        FilterType::Laplacian => Ok(apply_per_channel(img, |ch| {
            filters::highpass::laplacian(ch)
        })),
        FilterType::Sharpen => Ok(apply_per_channel(img, |ch| {
            filters::highpass::sharpen(ch)
        })),
        FilterType::SobelEdge => Ok(apply_per_channel(img, |ch| {
            filters::highpass::sobel_edge(ch)
        })),
        FilterType::PrewittEdge => Ok(apply_per_channel(img, |ch| {
            filters::highpass::prewitt_edge(ch)
        })),
        FilterType::HighPass => Ok(apply_per_channel(img, |ch| {
            filters::highpass::high_pass(ch)
        })),
        FilterType::HighBoost => Ok(apply_per_channel(img, |ch| {
            filters::highpass::high_boost(ch, params.boost_a)
        })),

        FilterType::ScharrEdge => Ok(apply_per_channel(img, |ch| {
            filters::highpass::scharr_edge(ch)
        })),
        FilterType::RobertsCross => Ok(apply_per_channel(img, |ch| {
            filters::highpass::roberts_cross(ch)
        })),
        FilterType::CannyEdge => Ok(apply_per_channel(img, |ch| {
            filters::highpass::canny_edge(ch, params.canny_low, params.canny_high)
        })),
        FilterType::LaplacianOfGaussian => Ok(apply_per_channel(img, |ch| {
            filters::highpass::laplacian_of_gaussian(ch, params.kernel_size, params.sigma)
        })),
        FilterType::DifferenceOfGaussians => Ok(apply_per_channel(img, |ch| {
            filters::highpass::difference_of_gaussians(ch, params.dog_sigma1, params.dog_sigma2)
        })),
        FilterType::Emboss => Ok(apply_per_channel(img, |ch| {
            filters::highpass::emboss(ch)
        })),
        FilterType::UnsharpMask => Ok(apply_per_channel(img, |ch| {
            filters::highpass::unsharp_mask(ch, params.unsharp_strength, params.unsharp_sigma)
        })),
        FilterType::GaborFilter => Ok(apply_per_channel(img, |ch| {
            filters::highpass::gabor_filter(ch, params.gabor_theta, params.gabor_lambda, params.gabor_sigma)
        })),

        FilterType::Erosion => Ok(apply_per_channel(img, |ch| {
            filters::morphology::erosion(ch, params.kernel_size)
        })),
        FilterType::Dilation => Ok(apply_per_channel(img, |ch| {
            filters::morphology::dilation(ch, params.kernel_size)
        })),

        FilterType::LogicalAnd => {
            let mask = mask.ok_or("Mask image required for Logical AND")?;
            Ok(apply_per_channel(img, |ch| {
                filters::logical::logical_and(ch, mask)
            }))
        }

        FilterType::AsciiArt => Ok(filters::ascii::ascii_art(img)),
    }
}
