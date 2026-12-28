// Places at even distances along a way.

fn between(a, b, t)
    return a + (b - a) * t
end

fn mix(a, b, t)
    return [between(a[0], b[0], t), between(a[1], b[1], t), between(a[2], b[2], t)]
end

export fn distance(a, b)
    let x, y, z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    return math.sqrt(x * x + y * y + z * z)
end

// `places` (as cadmium.pick gives them), and in their stead those `apart` from each other along
// the way from one to the next. The first is always one.
export fn along(places, apart)
    if len(places) == 0 then return [] end
    let out = [places[0]]
    let left = apart
    for i in 1..len(places)
        let a, b = places[i - 1], places[i]
        let long = distance(a.position, b.position)
        let at = left
        while at <= long
            let t = at / long
            push(out, &<
                position = mix(a.position, b.position, t),
                normal = mix(a.normal, b.normal, t),
                set = (t < 0.5 and a.set or b.set),
            >)
            at += apart
        end
        left = at - long
    end
    return out
end
