import "cadmium"

fn names()
    let out = []
    for layer in cadmium.info()?.texture_sets[0].layers push(out, layer.name) end
    return out
end

export fn test_it_adds_two_layers_once()
    let before = len(names()?)
    cadmium.run_action("Weather this Texture Set")?
    cadmium.run_action("Weather this Texture Set")?
    let after = names()?
    assert(len(after) == before + 2, "two layers more, not four")
    assert(array.contains(after, "Worn edges") and array.contains(after, "Settled dirt"), "by their names")
end

export fn test_the_sliders_change_what_is_there()
    cadmium.set_row("Weathering", "Worn edges", 0.3)?
    cadmium.run_action("Weather this Texture Set")?
    let mask = cadmium.mask("Worn edges", null)?
    assert(math.abs(mask.effects[0].kind.generator.level - 0.3) < 0.001, "it starts as it is set")
    cadmium.set_row("Weathering", "Worn edges", 0.8)?
    mask = cadmium.mask("Worn edges", null)?
    assert(math.abs(mask.effects[0].kind.generator.level - 0.8) < 0.001, "and follows the slider")
end
