// Rivets: a tool. Drag over the model, and rivets are set at even distances along the way.
import "cadmium"
import "row" as row

let size = 0.02
let apart = 0.08
let height = 0.5

// The rivets go on a layer of their own, which is made when it is missing.
fn layer_for(set)
    for s in cadmium.info()?.texture_sets
        if s.name == set then
            for layer in s.layers
                if layer.name == "Rivets" and layer.kind == "paint" then return layer.id end
            end
        end
    end
    return cadmium.add_layer(&< name = "Rivets", set = set >)?
end

cadmium.tool("Rivets", &<
    symbol = "R",
    info = "Drag along an edge: rivets are set at even distances when you let go.",
    rows = fn()
        return [
            cadmium.slider("Size", size, &< min = 0.002, max = 0.1, log = true, unit = "m" >, fn(v) size = v end),
            cadmium.slider("Apart", apart, &< min = 0.005, max = 0.5, log = true, unit = "m" >, fn(v) apart = v end),
            cadmium.slider("Height", height, &< min = 0, max = 1 >, fn(v) height = v end),
        ]
    end,
    release = fn(stroke)
        // Where the pointer went over the model (nothing is there where it was beside it).
        let places = []
        for hit in cadmium.pick(stroke.rays)?
            if hit != null then push(places, hit) end
        end
        for place in row.along(places, apart)
            // From just outside the surface straight onto it: a round rivet wherever one looks from.
            let p, n = place.position, place.normal
            let ray = [p[0] + n[0], p[1] + n[1], p[2] + n[2], -n[0], -n[1], -n[2]]
            cadmium.paint(layer_for(place.set)?, &<
                set = place.set, rays = [ray], size = size, hardness = 0.6,
                height = height, metallic = 1, roughness = 0.4, base_color = "#77797d",
            >)?
        end
    end,
>)
