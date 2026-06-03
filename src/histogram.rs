use egui_plot::{Bar, BarChart, Plot};

/// Draw a histogram plot using egui_plot.
pub fn draw_histogram(ui: &mut egui::Ui, hist: &[u32; 256], _title: &str, id_salt: &str) {
    let bars: Vec<Bar> = hist
        .iter()
        .enumerate()
        .map(|(i, &count)| Bar::new(i as f64, count as f64).width(1.0))
        .collect();

    let chart = BarChart::new(bars)
        .color(egui::Color32::from_rgb(79, 195, 247))
        .name("Pixel Frequency");

    Plot::new(id_salt)
        .height(180.0)
        .show_axes(true)
        .show_grid(true)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .x_axis_label("Pixel Value")
        .y_axis_label("Frequency")
        .show(ui, |plot_ui| {
            plot_ui.bar_chart(chart);
        });
}
