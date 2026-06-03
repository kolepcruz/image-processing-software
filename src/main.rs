mod app;
mod filters;
mod histogram;
mod image_utils;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 850.0])
            .with_min_inner_size([900.0, 600.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Image Processing Studio",
        options,
        Box::new(|cc| Ok(Box::new(app::ImageApp::new(cc)))),
    )
}
