//! `cadmium-cli`: the headless modes of the desktop app as a console program, so their output
//! and errors reach the terminal (see `cadmium_core::cli`).

fn main() {
    cadmium_core::diagnostics::init(cadmium_core::cli::diagnostics());
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = cadmium_core::cli::run(&args).unwrap_or_else(|| {
        eprintln!(
            "cadmium-cli runs the headless modes; open models and projects with `cadmium`.\n{}",
            cadmium_core::cli::USAGE
        );
        2
    });
    std::process::exit(code);
}
