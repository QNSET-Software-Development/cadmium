import "cadmium"
import "godot" as godot

fn opened(file)
    cadmium.import_file("STL model", file)?
    return cadmium.info()?
end

export fn test_both_kinds_of_stl_files_are_read()
    for file in ["tests/tetra.stl", "tests/tetra_text.stl"]
        let info = opened(file)?
        assert(info.triangles == 4, _"{file}: four triangles, not {info.triangles}")
        assert(math.abs(info.size[0] - 0.01) < 0.0001, _"{file}: ten millimeters wide, not {info.size[0]} m")
    end
end

export fn test_other_files_are_refused()
    let gone, err = cadmium.import_file("STL model", "plugin.json")
    assert(err != null and err.message == "it is no STL file, or a damaged one", "it says why")
end

export fn test_materials_name_their_textures()
    let all = godot.materials([
        &< path = "C:\\out\\Crate_BaseColor.png", texture_set = "Crate", components = ["Base Color R", "Base Color G", "Base Color B"] >,
        &< path = "/out/Crate_ORM.png", texture_set = "Crate", components = ["Mixed AO", "Roughness", "Metallic"] >,
    ])
    let text = all["Crate"]
    assert(string.contains(text, "path=\"Crate_BaseColor.png\" id=\"1\""), text)
    assert(string.contains(text, "albedo_texture = ExtResource(\"1\")"), text)
    assert(string.contains(text, "roughness_texture = ExtResource(\"2\")\nroughness_texture_channel = 1"), text)
    assert(string.contains(text, "load_steps=3"), text)
end
