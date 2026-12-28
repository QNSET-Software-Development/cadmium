use super::*;

/// A small configuration of the kinds of things there are, of its own making.
const SMALL: &str = r#"
ocio_profile_version: 2.1
search_path: luts
roles:
  scene_linear: lin_ap1
  aces_interchange: AP0
shared_views:
  - !<View> {name: Video 1, view_transform: SDR 1, display_colorspace: <USE_DISPLAY_NAME>}
  - !<View> {name: Video 2, view_transform: SDR 2, display_colorspace: <USE_DISPLAY_NAME>}
  - !<View> {name: Flat, view_transform: Flat, display_colorspace: <USE_DISPLAY_NAME>}
displays:
  Screen:
    - !<View> {name: Raw, colorspace: Raw}
    - !<View> {name: Log, colorspace: Log}
    - !<View> {name: Lifted, view_transform: Flat, display_colorspace: Screen, looks: Lift}
    - !<View> {name: Odd, colorspace: Odd}
    - !<View> {name: Table, colorspace: Table}
    - !<Views> [Video 1, Video 2, Flat]
  Hidden:
    - !<View> {name: Raw, colorspace: Raw}
active_displays: [Screen]
active_views: [Video 2, Video 1, Flat, Log, Lifted, Table, Odd, Raw]
looks:
  - !<Look>
    name: Lift
    process_space: lin_ap1
    transform: !<CDLTransform> {slope: [2, 2, 2], sat: 0.5}
view_transforms:
  - !<ViewTransform>
    name: Flat
    from_scene_reference: !<BuiltinTransform> {style: UTILITY - ACES-AP0_to_CIE-XYZ-D65_BFD}
  - !<ViewTransform>
    name: SDR 1
    from_scene_reference: !<BuiltinTransform> {style: ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - SDR-VIDEO_1.0}
  - !<ViewTransform>
    name: SDR 2
    from_scene_reference: !<BuiltinTransform> {style: ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - SDR-100nit-REC709_2.0}
display_colorspaces:
  - !<ColorSpace>
    name: Screen
    from_display_reference: !<BuiltinTransform> {style: DISPLAY - CIE-XYZ-D65_to_sRGB}
colorspaces:
  - !<ColorSpace>
    name: AP0
  - !<ColorSpace>
    name: ACEScg
    aliases: [lin_ap1]
    to_scene_reference: !<BuiltinTransform> {style: ACEScg_to_ACES2065-1}
  - !<ColorSpace>
    name: Log
    from_scene_reference: !<GroupTransform>
      children:
        - !<ColorSpaceTransform> {src: AP0, dst: ACEScg}
        - !<AllocationTransform> {allocation: lg2, vars: [-10, 10]}
  - !<ColorSpace>
    name: Table
    from_scene_reference: !<FileTransform> {src: missing.cube}
  - !<ColorSpace>
    name: Odd
    from_scene_reference: !<GradingToneTransform> {}
  - !<ColorSpace>
    name: Raw
    isdata: true
"#;

fn small() -> Config {
    Config::parse(SMALL, PathBuf::from("nowhere")).expect("read")
}

fn near(got: Vec3, expected: [f32; 3], by: f32, what: &str) {
    let off = (got - Vec3::from(expected)).abs().max_element();
    assert!(off < by, "{what}: {got} is not {expected:?}");
}

#[test]
fn views_are_listed_as_the_configuration_wants_them() {
    let c = small();
    assert_eq!(c.displays.len(), 1);
    let names: Vec<&str> = c.displays[0].1.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "Video 2", "Video 1", "Flat", "Log", "Lifted", "Table", "Odd", "Raw"
        ]
    );
}

/// Values OpenColorIO 2.5 gives for the same transforms of linear Rec. 709.
#[test]
fn aces_outputs_are_opencolorios() {
    let c = small();
    let colors = [
        [0.18, 0.18, 0.18],
        [1.0, 1.0, 1.0],
        [0.8, 0.1, 0.05],
        [0.05, 0.6, 0.1],
        [0.02, 0.05, 0.9],
        [16.0, 3.0, 0.5],
        [0.001, 0.002, 0.003],
    ];
    for (view, expected) in [("Video 1", ACES1), ("Video 2", ACES2)] {
        let show = c.view("Screen", view).expect("known");
        for (color, e) in colors.iter().zip(expected) {
            near(
                show(Vec3::from(*color)),
                e,
                0.004,
                &format!("{view} of {color:?}"),
            );
        }
    }
}

const ACES1: [[f32; 3]; 7] = [
    [0.35595, 0.35595, 0.35595],
    [0.81197, 0.81198, 0.81197],
    [0.74398, 0.25993, 0.16196],
    [0.20091, 0.69647, 0.28355],
    [-0.13111, 0.13018, 0.79847],
    [1.01767, 0.95197, 0.83811],
    [-3e-05, -0.0, 0.00046],
];
const ACES2: [[f32; 3]; 7] = [
    [0.34919, 0.34919, 0.34919],
    [0.70668, 0.70668, 0.70668],
    [0.72058, 0.26366, 0.17904],
    [0.24611, 0.61504, 0.30057],
    [0.05252, 0.14107, 0.74691],
    [1.00001, 0.89508, 0.8409],
    [0.00011, 0.00025, 0.00039],
];

#[test]
fn steps_are_taken_in_order() {
    let c = small();
    let srgb = crate::color::linear_to_srgb;
    let flat = c.view("Screen", "Flat").expect("known");
    let color = Vec3::new(0.5, 0.2, 0.7);
    near(flat(color), color.map(srgb).to_array(), 1e-4, "as it is");
    let lifted = c.view("Screen", "Lifted").expect("known");
    near(
        lifted(Vec3::splat(0.2)),
        [srgb(0.4); 3],
        1e-4,
        "a grey, lifted",
    );
    let dull = lifted(color) - flat(color * 2.0);
    assert!(dull.y > 0.02, "less colourful: {dull}");
    let log = c.view("Screen", "Log").expect("known");
    near(log(Vec3::splat(1.0)), [0.5; 3], 1e-4, "in stops");
    near(log(Vec3::splat(4.0)), [0.6; 3], 1e-4, "in stops");
    let raw = c.view("Screen", "Raw").expect("known");
    near(raw(color), color.to_array(), 1e-6, "raw");
    // The table shows what the steps do.
    let table = c.table("Screen", "Flat").expect("made");
    let shown = table.show(color).map(srgb);
    near(shown, color.map(srgb).to_array(), 0.01, "by the table");
}

/// A table on another computer is as good as missing: it is not looked for.
#[test]
fn tables_on_other_computers_are_not_looked_for() {
    let e = small()
        .file("//127.0.0.1/none/a.cube")
        .expect_err("missing");
    assert!(e.contains("missing"), "{e}");
}

#[test]
fn what_is_not_known_is_said() {
    let c = small();
    for (view, why) in [
        ("Odd", "GradingToneTransform"),
        ("Table", "missing.cube"),
        ("None", "None"),
    ] {
        let e = c.view("Screen", view).err().expect("refused");
        assert!(e.contains(why), "{e}");
    }
    for text in ["a: 1", "ocio_profile_version: 2\ncolorspaces: []\n"] {
        assert!(Config::parse(text, PathBuf::new()).is_err());
    }
    // Spaces that are made of each other.
    let round = "ocio_profile_version: 2\ndisplays:\n  S:\n    - !<View> {name: V, colorspace: A}\n\
                 colorspaces:\n  - !<ColorSpace>\n    name: A\n    \
                 from_reference: !<ColorSpaceTransform> {src: B, dst: A}\n  - !<ColorSpace>\n    \
                 name: lin_rec709\n  - !<ColorSpace>\n    name: B\n";
    let c = Config::parse(round, PathBuf::new()).expect("read");
    let e = c.view("S", "V").err().expect("refused");
    assert!(e.contains("without an end"), "{e}");
}

/// Compares with values OpenColorIO itself gave, for configurations that are not in this
/// repository: `*.ocio` beside `*.json` (`colors`, and `views` by "display / view") in the folder
/// `CADMIUM_OCIO` names.
#[test]
#[ignore = "needs configurations and their values, in the folder CADMIUM_OCIO"]
fn whole_configurations_are_shown_as_opencolorio_does() {
    let folder = PathBuf::from(std::env::var("CADMIUM_OCIO").expect("CADMIUM_OCIO"));
    let mut wrong = 0;
    for f in std::fs::read_dir(&folder).expect("a folder").flatten() {
        let json = f.path();
        if json.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let read = std::fs::read_to_string(&json).expect("read");
        let values: serde_json::Value = serde_json::from_str(&read).expect("json");
        let path = match values["config"].as_str() {
            Some(p) => PathBuf::from(p),
            None => json.with_extension("ocio"),
        };
        let config = Config::read(&path).expect("read");
        let colors: Vec<[f32; 3]> =
            serde_json::from_value(values["colors"].clone()).expect("colors");
        println!("{}", path.display());
        for (display, views) in &config.displays {
            for v in views {
                let name = format!("{display} / {}", v.name);
                let expected: Vec<Vec<f32>> =
                    match serde_json::from_value(values["views"][&name].clone()) {
                        Ok(e) => e,
                        Err(_) => continue,
                    };
                match config.view(display, &v.name) {
                    Err(e) => println!("  --    {name}: {e}"),
                    Ok(show) => {
                        // (As screens show it: 0 to 1.)
                        let unit = |v: Vec3| v.clamp(Vec3::ZERO, Vec3::ONE);
                        let off = colors.iter().zip(&expected).map(|(c, e)| {
                            let e = Vec3::from_slice(e);
                            let d = (unit(show(Vec3::from(*c))) - unit(e)).abs().max_element();
                            (d, *c)
                        });
                        let most = off.max_by(|a, b| a.0.total_cmp(&b.0)).expect("colours");
                        let bad = most.0.is_nan() || most.0 >= 0.004;
                        wrong += u32::from(bad);
                        println!(
                            "  {:.4}{} {name} {:?}",
                            most.0,
                            if bad { "!" } else { " " },
                            most.1
                        );
                    }
                }
            }
        }
    }
    assert_eq!(wrong, 0, "views that are not shown as they should be");
}
