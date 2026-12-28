// A mask of chipped paint, built of the nodes of the graph editor: it is drawn on the graphics
// card, and shows in the editor like every other graph.

export const NAME = "Paint Chips"

export fn graph()
    return &<
        name = NAME,
        info = "Paint that came off in chips.",
        params = [
            &< key = "size", name = "Size", kind = "value", default = [10, 10, 10], min = 1, max = 40, whole = true >,
            &< key = "amount", name = "Amount", kind = "value", default = [0.5, 0.5, 0.5], min = 0, max = 1 >,
        ],
        nodes = [
            &< id = 1, kind = "parameter", key = "size" >,
            &< id = 2, kind = "parameter", key = "amount" >,
            // Large patches, with ragged borders.
            &< id = 3, kind = "warp", seed = 4, inputs = &< scale = 16, detail = 3, strength = 0.02 > >,
            &< id = 4, kind = "noise", seed = 7, inputs = &<
                position = &< node = 3 >, scale = &< node = 1 >, detail = 5,
            > >,
            &< id = 5, kind = "threshold", inputs = &<
                value = &< node = 4 >, level = &< node = 2 >, contrast = 0.9,
            > >,
            &< id = 6, kind = "output", inputs = &< value = &< node = 5 > > >,
        ],
    >
end
