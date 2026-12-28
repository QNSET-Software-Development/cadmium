// Exchange: a file format Cadmium does not read by itself, and one it does not write.
import "cadmium"
import "stl" as stl
import "godot" as godot

cadmium.importer("STL model", ["stl"], fn(file)
    let mesh = stl.read(file.path)?
    cadmium.open_mesh(mesh, &< name = file.name >)?
    // STL files say nothing of their unit; what is printed is made in millimetres.
    cadmium.set_model_size(&< unit = 0.001 >)?
end)

cadmium.exporter("Godot materials", &<
    info = "A .tres file for each Texture Set, beside its textures.",
>, fn(done)
    for name, text in godot.materials(done.files)
        cadmium.write_text(_"{done.folder}/{name}.tres", text, null)?
    end
end)
