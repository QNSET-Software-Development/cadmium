import "cadmium"
import "row" as row

fn place(x)
    return &< position = [x, 0, 0], normal = [0, 0, 1], set = "A" >
end

export fn test_places_are_evenly_apart()
    let all = row.along([place(0), place(0.25), place(1)], 0.1)
    assert(len(all) == 11, _"eleven places, not {len(all)}")
    for i in 0..len(all)
        assert(math.abs(all[i].position[0] - i * 0.1) < 0.000001, _"place {i}")
    end
    assert(len(row.along([], 0.1)) == 0, "none along no way")
end

export fn test_a_stroke_sets_a_row_on_its_own_layer()
    cadmium.set_row("Rivets", "Apart", 0.1)?
    cadmium.use_tool("Rivets", [[-0.3, 0, 5, 0, 0, -1], [0.3, 0, 5, 0, 0, -1], [9, 9, 9, 0, 0, 1]])?
    let found = null
    for set in cadmium.info()?.texture_sets
        for layer in set.layers
            if layer.name == "Rivets" then found = layer end
        end
    end
    assert(found != null, "the layer is made")
    assert(found.strokes == 7, _"seven rivets, not {found.strokes}")
end
