// Models in STL files: triangles, each with three corners of its own. The corners that are in the
// same place are put together, so that the model is one surface again.
import "cadmium"

const HEAD = 84
const TRIANGLE = 50

// The dict in `d` called `key`, made when it is missing.
fn inside(d, key)
    let found = d[key]
    if found == null then
        found = &< >
        d[key] = found
    end
    return found
end

// `corners`: nine numbers to a triangle.
fn joined(corners)
    let positions, triangles, known = [], [], &< >
    for i in 0..len(corners) step 3
        let x, y, z = corners[i], corners[i + 1], corners[i + 2]
        // (Dicts of numbers in each other: far quicker than a text of the three as the key.)
        let there = inside(inside(known, x), y)
        let at = there[z]
        if at == null then
            at = len(positions) / 3
            there[z] = at
            push(positions, x)
            push(positions, y)
            push(positions, z)
        end
        push(triangles, at)
    end
    // (Triangles without an area are no use to anyone.)
    let kept = []
    for i in 0..len(triangles) step 3
        let a, b, c = triangles[i], triangles[i + 1], triangles[i + 2]
        if a != b and b != c and c != a then
            push(kept, a)
            push(kept, b)
            push(kept, c)
        end
    end
    return &< positions = positions, triangles = kept, materials = ["Model"] >
end

fn binary(path, count)
    // Each triangle: its normal, three corners, and two bytes of nothing in particular.
    let corners = cadmium.read_data(path, &<
        type = "f32", offset = HEAD + 12, group = 9, stride = TRIANGLE, count = count * 9,
    >)?
    return joined(corners)
end

fn written(path)
    let corners = []
    for line in string.split(cadmium.read_text(path)?, "\n")
        line = string.trim(line)
        if string.starts_with(line, "vertex") then
            for word in string.split(string.sub(line, 7), " ")
                let number = tonumber(word)
                if number != null then push(corners, number) end
            end
        end
    end
    return joined(corners)
end

export fn read(path)
    let count = cadmium.read_data(path, &< type = "u32", offset = HEAD - 4, count = 1 >)?
    let head = cadmium.read_data(path, &< offset = 0, count = 5 >)?
    // Both kinds may start with "solid": only the binary one is as long as it says.
    let size = cadmium.file_size(path)?
    let mesh = null
    if len(count) == 1 and size == HEAD + count[0] * TRIANGLE then
        mesh = binary(path, count[0])?
    elseif len(head) == 5 and head[0] == 115 and head[1] == 111 then
        mesh = written(path)?
    end
    if mesh == null or len(mesh.triangles) == 0 then
        return null, Err("FormatError", "it is no STL file, or a damaged one")
    end
    return mesh
end
