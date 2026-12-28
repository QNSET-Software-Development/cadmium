// Weathering: worn edges and dirt, kept as ordinary layers that can be changed by hand afterwards.
import "cadmium"
import "chips" as chips

const METAL = "Worn edges"
const DIRT = "Settled dirt"

// What the panel is set to: as it was left the last time.
let wear = cadmium.get_setting("wear", 0.5)
let dirt = cadmium.get_setting("dirt", 0.4)
let color = cadmium.get_setting("color", "#8d9096")

cadmium.add_graph(chips.graph(), null)

// The active Texture Set's layer called `name`, or null.
fn find_layer(name)
    let selected = cadmium.selection()?
    for set in cadmium.info()?.texture_sets
        if set.name == selected.set then
            for layer in set.layers
                if layer.name == name then return layer end
            end
        end
    end
    return null
end

fn is_baked()
    let selected = cadmium.selection()?
    for set in cadmium.info()?.texture_sets
        if set.name == selected.set then return set.baked end
    end
    return false
end

fn weather()
    // Both masks follow the shape of the model, so they need its mesh maps.
    if not is_baked()? then cadmium.bake(null)? end
    if find_layer(DIRT)? == null then
        let layer = cadmium.add_layer(&< kind = "fill", name = DIRT >)?
        cadmium.set_fill(layer, &< base_color = "#2b2419", roughness = 0.95, metallic = 0 >)?
        cadmium.add_effect(layer, "dirt", &< name = "Dirt", level = dirt >)?
    end
    if find_layer(METAL)? == null then
        let layer = cadmium.add_layer(&< kind = "fill", name = METAL >)?
        cadmium.set_fill(layer, &< base_color = color, roughness = 0.35, metallic = 1 >)?
        cadmium.add_effect(layer, "edge_wear", &< name = "Edges", level = wear >)?
        cadmium.add_effect(layer, "graph", &<
            name = "Chips", graph = chips.NAME, blend = "Multiply", values = &< amount = 0.8 >,
        >)?
    end
end

// How strong an effect is on the layer that is there (the user may have changed or undone it), or as
// the panel is set.
fn level_of(name, effect, set)
    let mask = cadmium.mask(name, null)
    if mask != null then
        for e in mask.effects
            if e.name == effect then return e.kind.generator.level end
        end
    end
    return set
end

// Has a setting take effect on the layer that is there, if there is one.
fn change(name, effect, level)
    if find_layer(name)? != null then
        cadmium.set_effect(name, effect, &< level = level >)?
    end
end

cadmium.action("Weather this Texture Set", &<
    info = "Adds worn edges and dirt, as set in the Plugins panel",
>, weather)

cadmium.panel("Weathering", null, fn()
    let there = false
    let selected = cadmium.selection()
    if selected != null then
        there = find_layer(METAL) != null or find_layer(DIRT) != null
    end
    return [
        cadmium.slider("Worn edges", level_of(METAL, "Edges", wear), null, fn(v)
            wear = v
            cadmium.set_setting("wear", v)?
            change(METAL, "Edges", v)?
        end),
        cadmium.slider("Dirt", level_of(DIRT, "Dirt", dirt), null, fn(v)
            dirt = v
            cadmium.set_setting("dirt", v)?
            change(DIRT, "Dirt", v)?
        end),
        cadmium.color("Metal", color, fn(v)
            color = v
            cadmium.set_setting("color", v)?
            if find_layer(METAL)? != null then
                cadmium.set_fill(METAL, &< base_color = v >)?
            end
        end),
        there and cadmium.text("The sliders change the layers that are there.")
            or cadmium.button("Weather this Texture Set", weather),
    ]
end)
