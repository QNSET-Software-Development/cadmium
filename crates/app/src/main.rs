//! The Cadmium desktop application: an egui window (eframe on wgpu) around the UI-free
//! `cadmium-core` session.
//!
//! Usage:
//! * `cadmium [mesh.glb | mesh.fbx | mesh.usd | mesh.obj | project.cdproj | fixture:<name>]`
//! * `cadmium --snapshot ...`, `cadmium --serve`: the headless modes of `cadmium_core::cli`
//!   (also built as the console program `cadmium-cli`, which prints to the terminal; this one
//!   has no console in release builds on Windows)
//! * `cadmium --ui-script steps.txt [--window-rect x,y,w,h] [--recovery-dir dir] [target]`:
//!   scripted UI test (see `automation.rs`); the window opens inactive at `window-rect`
//!   (position in physical pixels, size in logical points), settings are neither read nor
//!   saved, and autosave/recovery only run in `--recovery-dir` when given.

// Release builds are GUI applications on Windows (no console window); debug builds keep the
// console for log output.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod automation;
mod bake;
mod crash_window;
mod decal_rows;
mod dialogs;
mod dock;
mod export;
mod files;
mod find;
mod form;
mod form_ui;
mod gpu_textures;
mod graph_editor;
mod graph_rows;
mod input;
mod keys;
mod layers;
mod overlays;
mod panels;
mod persist;
mod picture_rows;
mod plugins;
mod preset_rows;
mod splash;
mod start;
mod surface_rows;
mod theme;
mod uv;
mod uv_panel;
mod view_effects;
mod view_render;
mod view_windows;
mod viewport;
mod watcher;

use cadmium_core::session::{Level, PendingAction, Session};
use eframe::egui_wgpu;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Default)]
struct Args {
    initial: Option<String>,
    script: Option<String>,
    rect: Option<[f32; 4]>,
    recovery_dir: Option<PathBuf>,
    settings_file: Option<PathBuf>,
    /// Show the start box in a scripted run too.
    splash: bool,
}

fn parse_args() -> Args {
    let mut out = Args::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--ui-script" => out.script = args.next(),
            "--recovery-dir" => out.recovery_dir = args.next().map(PathBuf::from),
            "--settings-file" => out.settings_file = args.next().map(PathBuf::from),
            "--splash" => out.splash = true,
            // The watcher's (see watcher.rs).
            "--watch" | "--no-watch" => {}
            "--crash-ui-script" => {
                args.next();
            }
            "--window-rect" => {
                let v: Vec<f32> = args
                    .next()
                    .unwrap_or_default()
                    .split(',')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect();
                out.rect = (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]]);
            }
            _ => out.initial = Some(a),
        }
    }
    out
}

/// Creates the wgpu device Cadmium and egui share, with the adapter's real limits (large
/// texture arrays for paint layers, big textures) and the optional features Cadmium uses.
fn gpu() -> Result<egui_wgpu::WgpuSetupExisting, String> {
    let mut desc = cadmium_gpu::instance_descriptor();
    // The Vulkan validation layer (on by default in debug builds) is noisy and slow; enable it
    // explicitly with WGPU_VALIDATION=1.
    desc.flags = wgpu::InstanceFlags::empty().with_env();
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU adapter: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cadmium"),
        required_features: cadmium_gpu::optional_features(&adapter),
        required_limits: cadmium_gpu::required_limits(&adapter),
        ..Default::default()
    }))
    .map_err(|e| format!("GPU device: {e}"))?;
    Ok(egui_wgpu::WgpuSetupExisting {
        instance,
        adapter,
        device,
        queue,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let scripted = args.iter().any(|a| a == "--ui-script");
    let headless = cadmium_core::cli::is_headless(&args);
    let at = watcher::value_of(&args, "--window-rect").and_then(|r| {
        let v: Vec<f32> = r.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (v.len() == 4).then(|| [v[0], v[1]])
    });
    // The crash report window, for a run that crashed unwatched (it starts this).
    if let Some(report) = watcher::value_of(&args, "--crash-report") {
        cadmium_core::diagnostics::init(cadmium_core::diagnostics::Options::default());
        crash_window::show(
            std::path::Path::new(&report),
            crash_window::Options {
                restart: Vec::new(),
                script: watcher::value_of(&args, "--crash-ui-script"),
                at,
            },
        );
        return;
    }
    // The desktop application runs watched, so that every crash ends with its report in a
    // window (see watcher.rs). Not the console modes, nor scripted runs unless they ask.
    let watched = std::env::var_os(cadmium_core::diagnostics::WATCHED_ENV).is_some();
    let watch = !headless
        && !watched
        && !args.iter().any(|a| a == "--no-watch")
        && (!scripted || args.iter().any(|a| a == "--watch"));
    if watch {
        cadmium_core::diagnostics::init(cadmium_core::diagnostics::Options {
            dir: watcher::log_dir(scripted),
            log_file: false,
            dialogs: false,
        });
        if let Some(code) = watcher::run(&args, at) {
            std::process::exit(code);
        }
        // (The run could not be started on its own: it runs here, unwatched.)
    } else {
        cadmium_core::diagnostics::init(if headless {
            cadmium_core::cli::diagnostics()
        } else {
            // The desktop app keeps a log file of each run and reports crashes (a watched run
            // leaves showing them to its watcher). A scripted run leaves the user's logs folder
            // alone (it writes there only when `CADMIUM_LOG_DIR` names a folder) and never
            // opens a dialog: nothing may take the focus on the user's desktop, and nobody is
            // there to close it.
            cadmium_core::diagnostics::Options {
                dir: watcher::log_dir(scripted),
                log_file: true,
                dialogs: !scripted && !watched,
            }
        });
    }
    if let Some(code) = cadmium_core::cli::run(&args) {
        std::process::exit(code);
    }
    if let Err(e) = run() {
        if scripted {
            log::error!("could not start: {e}");
        } else {
            cadmium_core::cli::report_startup_error(&e.to_string());
        }
        std::process::exit(1);
    }
}

/// The desktop app: opens the window and runs until it closes.
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    let args = parse_args();
    let automation = match &args.script {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|e| e.to_string())
                .and_then(|text| automation::Automation::from_script(&text))
                .map_err(|e| format!("{path}: {e}"))?,
        ),
        None => None,
    };
    let scripted = automation.is_some();
    if scripted {
        cadmium_core::dialog::use_scripted_answers();
    }

    let setup = gpu()?;
    let info = setup.adapter.get_info();
    let gpu_label = format!("{} \u{b7} {:?}", info.name, info.backend);
    cadmium_core::diagnostics::note(
        "Graphics",
        format!("{gpu_label} (driver {} {})", info.driver, info.driver_info),
    );
    let renderer = cadmium_renderer::Renderer::new(&setup.device, &setup.queue);
    let errors = cadmium_gpu::GpuErrors::catch(&setup.device);

    // A scripted run leaves the user's settings alone: it starts from the defaults and saves
    // nothing, unless it was given a settings file of its own.
    let own_settings = args.settings_file.is_some();
    if let Some(file) = args.settings_file {
        persist::use_file(file);
    }
    // The first run under the name Cadmium copies what Firefly kept (never in a scripted run:
    // it leaves the user's folders alone).
    if !scripted && let Some(note) = cadmium_core::carry_over_data() {
        log::info!("{note}");
    }
    let (settings, settings_notice) = if scripted && !own_settings {
        Default::default()
    } else {
        persist::load()
    };
    let context: Arc<OnceLock<egui::Context>> = Arc::default();
    let waker: cadmium_core::session::Waker = {
        let context = context.clone();
        Arc::new(move || {
            if let Some(ctx) = context.get() {
                ctx.request_repaint();
            }
        })
    };
    let mut session = Session::new(Some(renderer), gpu_label, settings, waker);
    // The computer's fonts take a moment to read: they are when text is first wanted.
    std::thread::spawn(|| {
        cadmium_image_io::vector::font_families();
    });
    if !scripted || own_settings {
        session.library_images = persist::library_images();
        session.environments = persist::environments();
        if let Some(folders) = persist::plugins() {
            session.use_plugins(folders);
        }
    }
    // GPU errors (running out of memory above all) are reported, never fatal.
    session.gpu_errors = Some(errors);
    // A mesh whose UVs look tiled is asked about (scripts and the headless tools fold it).
    session.uv_tiles = cadmium_core::workspace::UvTiles::Ask;
    if let Some(notice) = settings_notice {
        session.notify(Level::Warn, notice);
    }

    // Scripted runs leave the user's recovery folder alone (a test may name its own).
    let recovery = match args.recovery_dir {
        Some(dir) => Some(dir),
        None if !scripted => cadmium_core::recovery::Recovery::default_dir(),
        None => None,
    };
    if let Some(dir) = recovery {
        match cadmium_core::recovery::Recovery::start(&dir) {
            Ok((r, found)) => {
                session.recovery = Some(r);
                session.recoverable = found;
            }
            Err(e) => session.notify(
                Level::Warn,
                format!("Autosave is unavailable ({}: {e}).", dir.display()),
            ),
        }
    }
    // Open the command-line target, or the most recent file, or a demo mesh.
    let mut fresh = false;
    let target = args
        .initial
        .or_else(|| {
            session
                .settings
                .recent
                .first()
                .cloned()
                .filter(|r| session.settings.reopen_last && PathBuf::from(r).exists())
        })
        .unwrap_or_else(|| {
            fresh = true;
            format!("{}cube", cadmium_core::workspace::FIXTURE_PREFIX)
        });
    // The splash screen while that opens: the window starts small and borderless in the middle
    // of the screen (in a scripted run, where the window was asked to be), and becomes the
    // main window once the project is open.
    let main_window = match args.rect {
        Some(rect) => splash::MainWindow::Rect(rect),
        None => splash::MainWindow::Maximized,
    };
    let splash = ((!scripted && session.settings.show_splash) || args.splash)
        .then(|| splash::Splash::new(&target, main_window));
    session.perform(PendingAction::Open(target));
    // (Nothing was asked for, and there is nothing to go on with.)
    let welcome = fresh && session.settings.show_welcome;

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Cadmium")
        .with_drag_and_drop(true);
    if scripted {
        // Never take focus from whatever the user is doing.
        viewport = viewport.with_active(false);
    }
    if splash.is_some() {
        viewport = viewport
            .with_inner_size(splash::SPLASH_SIZE)
            .with_decorations(false)
            .with_resizable(false);
        if let Some([x, y, _, _]) = args.rect {
            viewport = viewport.with_position([x, y]);
        }
    } else {
        viewport = viewport
            .with_inner_size(splash::MAIN_SIZE)
            .with_min_inner_size(splash::MAIN_MIN_SIZE);
        match args.rect {
            Some([x, y, w, h]) => {
                viewport = viewport
                    .with_position([x, y])
                    .with_inner_size([w, h])
                    .with_maximized(false);
            }
            None if !scripted => viewport = viewport.with_maximized(true),
            None => {}
        }
    }
    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::Existing(setup),
            ..Default::default()
        },
        // Settings are Cadmium's own (persist.rs), not eframe's.
        persist_window: false,
        // The splash screen opens in the middle of the screen.
        centered: splash.is_some() && args.rect.is_none(),
        ..Default::default()
    };

    eframe::run_native(
        "Cadmium",
        options,
        Box::new(move |cc| {
            log::info!(
                "The window opened after {:.1} s",
                started.elapsed().as_secs_f32()
            );
            let _ = context.set(cc.egui_ctx.clone());
            theme::install_fonts(&cc.egui_ctx);
            // The brush pickers show every built-in alpha: drawn before they are opened.
            std::thread::spawn(cadmium_painting::draw_builtin_alphas);
            theme::apply(&cc.egui_ctx);
            let render = cc
                .wgpu_render_state
                .clone()
                .ok_or("the window has no wgpu renderer")?;
            let mut shell = app::Shell::new(session, render);
            shell.automation = automation;
            shell.ephemeral = scripted && !own_settings;
            shell.splash = splash;
            shell.scripted = scripted;
            shell.start.welcome = welcome;
            Ok(Box::new(shell))
        }),
    )?;
    Ok(())
}
