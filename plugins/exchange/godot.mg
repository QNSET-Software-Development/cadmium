// Godot's materials (StandardMaterial3D) as text, from the list of the textures of an export.

// What each kind of map is in a material: its slot, what turns it on, and for maps that hold several
// values in one texture, which of its channels this one is.
const CHANNELS = ["0", "1", "2", "3"]

fn slot(what, component)
    if what == "base color" then return [&< name = "albedo_texture" >] end
    if what == "normal" then return [&< name = "normal_texture", on = "normal_enabled = true" >] end
    if what == "emissive" then return [&< name = "emission_texture", on = "emission_enabled = true" >] end
    if what == "roughness" then
        return [&< name = "roughness_texture", on = "roughness_texture_channel = " + CHANNELS[component] >]
    end
    if what == "metallic" then
        return [&< name = "metallic_texture", on = "metallic = 1.0\nmetallic_texture_channel = " + CHANNELS[component] >]
    end
    if what == "mixed ao" or what == "ambient occlusion" then
        return [&< name = "ao_texture", on = "ao_enabled = true\nao_texture_channel = " + CHANNELS[component] >]
    end
    return []
end

// "Base Color R" is of the map "base color".
fn map_of(component)
    let what = string.lower(component)
    for end_ in [" r", " g", " b", " a"]
        if string.ends_with(what, end_) then return string.sub(what, 1, len(what) - 2) end
    end
    return what
end

// The material files to write: their texts by name.
export fn materials(files)
    let sets = &< >
    for file in files
        // (Godot has no textures of several UDIM tiles: the first tile is taken.)
        if file.udim == null or file.udim == 1001 then
            if sets[file.texture_set] == null then sets[file.texture_set] = &< used = &< >, textures = [], lines = [] > end
            let set = sets[file.texture_set]
            let id = tostring(len(set.textures) + 1)
            let useful = false
            for i, component in file.components
                // (A colour's three components are one map: the first stands for them.)
                let what = map_of(component)
                if set.used[what] == null then
                    for s in slot(what, i)
                        set.used[what] = true
                        useful = true
                        push(set.lines, _"{s.name} = ExtResource(\"{id}\")")
                        if s.on != null then push(set.lines, s.on) end
                    end
                end
            end
            if useful then
                let name = string.replace(file.path, "\\", "/")
                let parts = string.split(name, "/")
                push(set.textures, _"[ext_resource type=\"Texture2D\" path=\"{array.last(parts)}\" id=\"{id}\"]")
            end
        end
    end
    let out = &< >
    for name, set in sets
        let text = _"[gd_resource type=\"StandardMaterial3D\" load_steps={len(set.textures) + 1} format=3]\n\n"
        for line in set.textures text += line + "\n" end
        text += _"\n[resource]\nresource_name = \"{name}\"\n"
        for line in set.lines text += line + "\n" end
        out[name] = text
    end
    return out
end
