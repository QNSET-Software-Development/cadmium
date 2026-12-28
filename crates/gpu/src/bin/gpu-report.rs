//! Prints a JSON capability report for every GPU adapter. Attach its output to bug reports.

fn main() {
    let reports = cadmium_gpu::probe_all();
    if reports.is_empty() {
        eprintln!("No GPU adapters found. A Vulkan, D3D12 or Metal capable driver is required.");
        std::process::exit(1);
    }
    match serde_json::to_string_pretty(&reports) {
        Ok(json) => println!("{json}"),
        Err(e) => {
            eprintln!("could not format report: {e}");
            std::process::exit(1);
        }
    }
}
