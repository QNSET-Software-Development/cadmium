use crate::{Affected, Command, DocError, Project};

/// Bounded undo/redo built on reversible [`Command`]s.
///
/// Undo applies stored inverse commands; it never restores raster snapshots, so it remains
/// correct after resolution changes or cache eviction.
#[derive(Debug, Clone)]
pub struct History {
    undo: Vec<(String, Command)>,
    redo: Vec<(String, Command)>,
    limit: usize,
    /// The top undo entry may absorb further edits with the same label (a slider drag).
    open: bool,
    /// Where the steps start that are being put together into one ([`History::begin_group`]).
    group: Option<usize>,
}

impl Default for History {
    fn default() -> Self {
        History::new(500)
    }
}

impl History {
    pub fn new(limit: usize) -> Self {
        History {
            undo: Vec::new(),
            redo: Vec::new(),
            limit: limit.max(1),
            open: false,
            group: None,
        }
    }

    /// Applies `cmd` to `project` and records it under `label`. Clears the redo stack.
    pub fn execute(
        &mut self,
        project: &mut Project,
        label: impl Into<String>,
        cmd: Command,
    ) -> Result<Affected, DocError> {
        let (inverse, affected) = project.apply(cmd)?;
        self.undo.push((label.into(), inverse));
        // (Of steps that will be one, none is forgotten.)
        if self.undo.len() > self.limit && self.group != Some(0) {
            self.undo.remove(0);
            self.group = self.group.map(|g| g - 1);
        }
        self.redo.clear();
        self.open = false;
        Ok(affected)
    }

    /// Like [`History::execute`], but consecutive calls with the same `label` that set the same
    /// thing (the same layer's properties, say) collapse into one undo step until
    /// [`History::seal`] is called. Used for continuous edits such as dragging an opacity
    /// slider: undo returns to the value before the drag began.
    ///
    /// The same edit of *another* layer is a step of its own even without a seal in between:
    /// merged, it would be applied with nothing recorded to undo it.
    pub fn execute_merging(
        &mut self,
        project: &mut Project,
        label: impl Into<String>,
        cmd: Command,
    ) -> Result<Affected, DocError> {
        let label = label.into();
        let target = cmd.edit_target();
        if self.open
            && target.is_some()
            && self
                .undo
                .last()
                .is_some_and(|(l, inverse)| *l == label && inverse.edit_target() == target)
        {
            let (_, affected) = project.apply(cmd)?;
            self.redo.clear();
            return Ok(affected);
        }
        let affected = self.execute(project, label, cmd)?;
        self.open = true;
        Ok(affected)
    }

    /// Takes back the last step when it is an open one called `label`, as if it had not been: for
    /// edits that go on and are made anew from the start each time (a text being typed). What it
    /// affected, when there was one.
    pub fn take_back(
        &mut self,
        project: &mut Project,
        label: &str,
    ) -> Result<Option<Affected>, DocError> {
        if !self.open || self.undo.last().is_none_or(|(l, _)| l != label) {
            return Ok(None);
        }
        let Some((_, inverse)) = self.undo.pop() else {
            return Ok(None);
        };
        // (The step before it, which may have the same name, is not the one that goes on.)
        self.open = false;
        project.apply(inverse).map(|(_, affected)| Some(affected))
    }

    /// The steps from here on become one with [`History::end_group`].
    pub fn begin_group(&mut self) {
        self.open = false;
        self.group = Some(self.undo.len());
    }

    /// Where the steps start that are being put together.
    pub fn group_start(&self) -> Option<usize> {
        self.group
    }

    /// Puts the steps since [`History::begin_group`] together as one called `label`; if it
    /// `joins`, with the step before them too (they go on with what that did). Whether there were
    /// any.
    pub fn end_group(&mut self, label: impl Into<String>, joins: bool) -> bool {
        self.open = false;
        let Some(from) = self.group.take() else {
            return false;
        };
        if self.undo.len() <= from {
            return false;
        }
        let from = if joins { from.saturating_sub(1) } else { from };
        // (Undone, the last comes first.)
        let mut steps: Vec<Command> = self.undo.drain(from..).rev().map(|(_, c)| c).collect();
        let step = match steps.len() {
            1 => steps.remove(0),
            _ => Command::Batch(steps),
        };
        self.undo.push((label.into(), step));
        true
    }

    /// Ends the current merge group.
    pub fn seal(&mut self) {
        self.open = false;
    }

    pub fn undo(&mut self, project: &mut Project) -> Result<Option<Affected>, DocError> {
        self.open = false;
        Self::step(project, &mut self.undo, &mut self.redo)
    }

    pub fn redo(&mut self, project: &mut Project) -> Result<Option<Affected>, DocError> {
        self.open = false;
        Self::step(project, &mut self.redo, &mut self.undo)
    }

    fn step(
        project: &mut Project,
        from: &mut Vec<(String, Command)>,
        to: &mut Vec<(String, Command)>,
    ) -> Result<Option<Affected>, DocError> {
        let Some((label, cmd)) = from.pop() else {
            return Ok(None);
        };
        match project.apply(cmd.clone()) {
            Ok((inverse, affected)) => {
                to.push((label, inverse));
                Ok(Some(affected))
            }
            Err(e) => {
                // Leave the history consistent with the (unchanged) project.
                from.push((label, cmd));
                Err(e)
            }
        }
    }

    /// Whether the next undo (or redo) changes a Texture Set's resolution or a tile's: every
    /// raster of the set is rebuilt then, which takes long enough at large sizes to be done
    /// off the interface's thread, like the change itself.
    pub fn next_rebuilds(&self, redo: bool) -> bool {
        fn rebuilds(cmd: &Command) -> bool {
            match cmd {
                Command::SetResolution { .. }
                | Command::SetTileScale { .. }
                | Command::SetUvs(_) => true,
                Command::Batch(commands) => commands.iter().any(rebuilds),
                _ => false,
            }
        }
        let stack = if redo { &self.redo } else { &self.undo };
        stack.last().is_some_and(|(_, cmd)| rebuilds(cmd))
    }

    /// Steps that can be undone.
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    /// What was done, the first step first, and what was undone of it, the next to redo first.
    pub fn steps(&self) -> (Vec<&str>, Vec<&str>) {
        fn label((label, _): &(String, Command)) -> &str {
            label
        }
        let undone = self.redo.iter().rev().map(label).collect();
        (self.undo.iter().map(label).collect(), undone)
    }

    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|(l, _)| l.as_str())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|(l, _)| l.as_str())
    }

    pub fn clear(&mut self) {
        self.group = None;
        self.undo.clear();
        self.redo.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::project;
    use crate::{Layer, LayerContent, LayerId};
    use cadmium_painting::{BrushParams, ChannelValues, Stroke, StrokeSample, Tool};
    use glam::Vec3;

    #[test]
    fn a_stroke_is_replaced_removed_and_put_back() {
        let mut p = crate::tests::project();
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;
        let target = crate::StrokeTarget::Content;
        let strokes = |p: &Project| -> Vec<f32> {
            match &p.texture_sets[0].layers[0].content {
                LayerContent::Paint { strokes } => {
                    strokes.iter().map(|s| s.samples[0].position.x).collect()
                }
                _ => panic!("a paint layer"),
            }
        };
        let mut h = History::default();
        for x in [1.0, 2.0, 3.0] {
            let add = Command::AddStroke {
                set,
                layer,
                target,
                stroke: stroke(x),
            };
            h.execute(&mut p, "stroke", add).expect("stroke");
        }
        // The middle stroke replaced, then removed; each undone and redone.
        let replace = |index, stroke| Command::ReplaceStroke {
            set,
            layer,
            target,
            index,
            stroke,
        };
        h.execute(&mut p, "edit", replace(1, Some(stroke(20.0))))
            .expect("replace");
        assert_eq!(strokes(&p), [1.0, 20.0, 3.0]);
        h.execute(&mut p, "delete", replace(1, None))
            .expect("remove");
        assert_eq!(strokes(&p), [1.0, 3.0]);
        h.undo(&mut p).expect("undo");
        assert_eq!(strokes(&p), [1.0, 20.0, 3.0]);
        h.undo(&mut p).expect("undo");
        assert_eq!(strokes(&p), [1.0, 2.0, 3.0]);
        h.redo(&mut p).expect("redo");
        h.redo(&mut p).expect("redo");
        assert_eq!(strokes(&p), [1.0, 3.0]);
        // There is no stroke 2 now, and a fill layer has none at all.
        assert_eq!(
            p.apply(replace(2, Some(stroke(9.0)))),
            Err(DocError::NoStroke(layer))
        );
        assert_eq!(
            p.apply(Command::InsertStroke {
                set,
                layer,
                target,
                index: 3,
                stroke: stroke(9.0),
            }),
            Err(DocError::NoStroke(layer))
        );
        assert_eq!(strokes(&p), [1.0, 3.0]);
        p.validate().expect("valid");
    }

    fn stroke(x: f32) -> Stroke {
        Stroke {
            view: None,
            options: Default::default(),
            tool: Tool::Paint,
            brush: BrushParams::default(),
            values: ChannelValues::new(),
            seed: 0,
            samples: vec![StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position: Vec3::new(x, 0.0, 0.0),
                normal: Vec3::Z,
                view_dir: -Vec3::Z,
                pressure: 1.0,
                time: 0.0,
                surface: None,
                opacity: None,
                segment_start: false,
            }],
        }
    }

    fn strokes(p: &Project) -> usize {
        match &p.texture_sets[0].layers[0].content {
            LayerContent::Paint { strokes } => strokes.len(),
            _ => 0,
        }
    }

    /// The project without its id counter: ids taken by a command are not given back when it
    /// is undone.
    fn content(p: &Project) -> Project {
        Project {
            next_id: 0,
            ..p.clone()
        }
    }

    /// One command of every kind, in an order in which each can be applied: every one is
    /// undone to exactly the project before it and redone to exactly the project after it, and
    /// so is the whole sequence.
    #[test]
    fn every_command_undoes_and_redoes_exactly() {
        use crate::{
            BlendMode, FilterKind, LayerFilter, LayerProps, Mask, MaskBase, MaskEffect, Resource,
            ResourceKind, StrokeTarget,
        };
        use cadmium_material::Channel;
        let mut p = project();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let paint = p.texture_sets[0].layers[0].id;
        let graph_id = cadmium_graph::GraphId(p.allocate_id());
        let graph = cadmium_graph::Graph::new(graph_id, "Graph");
        let mut id = || LayerId(p.allocate_id());
        let (fill, group, inner, filter, effect, paint_effect) =
            (id(), id(), id(), id(), id(), id());
        let mut values = ChannelValues::new();
        values.insert(Channel::Roughness, [0.25; 4]);
        let mut mask = Mask::new(MaskBase::Black);
        mask.effects.push(MaskEffect::levels(effect));
        mask.effects.push(MaskEffect::paint(paint_effect));
        let mut bake = p.texture_sets[0].bake.clone();
        bake.ao_rays = 8;
        let resource = Resource::new("alpha", ResourceKind::BrushAlpha, vec![1, 2, 3, 4]);
        let rid = resource.id;
        let props = LayerProps {
            name: "Renamed".into(),
            visible: false,
            opacity: 0.5,
            blend: BlendMode::Multiply,
            locked: true,
            ..LayerProps::new("")
        };
        let filter_layer = Layer::filter(
            filter,
            "Blur",
            LayerFilter::new(FilterKind::defaults()[0], vec![Channel::Roughness]),
        );
        let mut sharper = LayerFilter::new(FilterKind::defaults()[1], vec![Channel::BaseColor]);
        sharper.channels.push(Channel::Height);
        let commands: Vec<(&str, Command)> = vec![
            (
                "stroke",
                Command::AddStroke {
                    set,
                    layer: paint,
                    target: StrokeTarget::Content,
                    stroke: stroke(1.0),
                },
            ),
            (
                "insert fill",
                Command::InsertLayer {
                    set,
                    parent: None,
                    index: 1,
                    layer: Layer::fill(fill, "Fill", values.clone()),
                },
            ),
            (
                "insert group",
                Command::InsertLayer {
                    set,
                    parent: None,
                    index: 0,
                    layer: Layer::group(group, "Group", vec![Layer::paint(inner, "Inner")]),
                },
            ),
            (
                "insert filter",
                Command::InsertLayer {
                    set,
                    parent: Some(group),
                    index: 1,
                    layer: filter_layer,
                },
            ),
            (
                "move into group",
                Command::MoveLayer {
                    set,
                    layer: fill,
                    parent: Some(group),
                    to_index: 1,
                },
            ),
            (
                "move out again",
                Command::MoveLayer {
                    set,
                    layer: inner,
                    parent: None,
                    to_index: 2,
                },
            ),
            (
                "props",
                Command::SetLayerProps {
                    set,
                    layer: fill,
                    props,
                },
            ),
            (
                "fill values",
                Command::SetLayerContent {
                    set,
                    layer: fill,
                    content: LayerContent::Fill {
                        values: ChannelValues::new(),
                        textures: None,
                    },
                },
            ),
            (
                "filter",
                Command::SetLayerContent {
                    set,
                    layer: filter,
                    content: LayerContent::Filter { filter: sharper },
                },
            ),
            (
                "mask",
                Command::SetLayerMask {
                    set,
                    layer: paint,
                    mask: Some(mask),
                },
            ),
            (
                "mask stroke",
                Command::AddStroke {
                    set,
                    layer: paint,
                    target: StrokeTarget::MaskEffect(paint_effect),
                    stroke: stroke(2.0),
                },
            ),
            (
                "remove mask stroke",
                Command::RemoveLastStroke {
                    set,
                    layer: paint,
                    target: StrokeTarget::MaskEffect(paint_effect),
                },
            ),
            (
                "no mask",
                Command::SetLayerMask {
                    set,
                    layer: paint,
                    mask: None,
                },
            ),
            (
                "tiled",
                Command::SetLayerTiled {
                    set,
                    layer: paint,
                    tiled: Some(crate::TiledMaterial { size: 512 }),
                },
            ),
            (
                "parts",
                Command::SetLayerParts {
                    set,
                    layer: paint,
                    parts: Some(crate::LayerParts {
                        only: true,
                        tiles: [1002].into(),
                        ..Default::default()
                    }),
                },
            ),
            (
                "resolution",
                Command::SetResolution {
                    set,
                    resolution: [1024, 1024],
                },
            ),
            (
                "tile scale",
                Command::SetTileScale {
                    set,
                    tile: 1002,
                    scale: 2,
                },
            ),
            (
                "tile scale back",
                Command::SetTileScale {
                    set,
                    tile: 1002,
                    scale: 0,
                },
            ),
            (
                "bake settings",
                Command::SetBakeSettings {
                    set,
                    settings: bake,
                },
            ),
            ("height scale", Command::SetHeightScale { set, scale: 2.0 }),
            (
                "surface",
                Command::SetSurface {
                    set,
                    surface: cadmium_material::SurfaceSettings {
                        ior: 1.33,
                        ..Default::default()
                    },
                },
            ),
            ("resource", Command::AddResource { resource }),
            ("remove resource", Command::RemoveResource { id: rid }),
            ("graph", Command::SetGraph(Box::new(graph.clone()))),
            (
                "edit graph",
                Command::SetGraph(Box::new(cadmium_graph::Graph {
                    name: "Other".into(),
                    ..graph
                })),
            ),
            ("remove graph", Command::RemoveGraph(graph_id)),
            ("remove group", Command::RemoveLayer { set, layer: group }),
            (
                "remove stroke",
                Command::RemoveLastStroke {
                    set,
                    layer: paint,
                    target: StrokeTarget::Content,
                },
            ),
            (
                "batch",
                Command::Batch(vec![
                    Command::SetHeightScale { set, scale: 0.5 },
                    Command::RemoveLayer { set, layer: inner },
                ]),
            ),
        ];
        let start = content(&p);
        let mut states = vec![start.clone()];
        for (label, cmd) in commands {
            let before = content(&p);
            h.execute(&mut p, label, cmd)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            p.validate().unwrap_or_else(|e| panic!("{label}: {e}"));
            let after = content(&p);
            assert_ne!(after, before, "{label} changes something");
            h.undo(&mut p).expect("undo");
            assert_eq!(content(&p), before, "{label} undone");
            h.redo(&mut p).expect("redo");
            assert_eq!(content(&p), after, "{label} redone");
            states.push(after);
        }
        // All the way back, and forward again.
        for state in states.iter().rev().skip(1) {
            h.undo(&mut p).expect("undo");
            assert_eq!(&content(&p), state);
        }
        assert_eq!(h.undo(&mut p), Ok(None), "nothing more to undo");
        for state in states.iter().skip(1) {
            h.redo(&mut p).expect("redo");
            assert_eq!(&content(&p), state);
        }
        assert_eq!(h.redo(&mut p), Ok(None), "nothing more to redo");
    }

    /// Groups nest to the limit and no further: a stack nested deeper could be neither
    /// composited nor saved, so the grouping that would do it is refused when it is asked
    /// for (it used to be allowed, and every save after it failed).
    #[test]
    fn groups_stop_nesting_at_the_limit() {
        use crate::{DocError, MAX_GROUP_DEPTH};
        let mut p = project();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let paint = p.texture_sets[0].layers[0].id;
        let wrap = |p: &mut Project, h: &mut History, layer: LayerId| {
            let (parent, index) = p.texture_sets[0].locate(layer).expect("layer");
            let gid = LayerId(p.allocate_id());
            h.execute(
                p,
                "Group layer",
                Command::Batch(vec![
                    Command::InsertLayer {
                        set,
                        parent,
                        index: index + 1,
                        layer: Layer::group(gid, "Group", Vec::new()),
                    },
                    Command::MoveLayer {
                        set,
                        layer,
                        parent: Some(gid),
                        to_index: 0,
                    },
                ]),
            )
            .map(|_| gid)
        };
        let mut top = paint;
        for _ in 0..MAX_GROUP_DEPTH - 1 {
            top = wrap(&mut p, &mut h, top).expect("within the limit");
        }
        p.validate()
            .expect("the deepest stack allowed is valid (and so can be saved)");
        let before = p.texture_sets.clone();
        assert_eq!(wrap(&mut p, &mut h, top), Err(DocError::TooDeep));
        assert_eq!(p.texture_sets, before, "a refused grouping changes nothing");
        // Neither can a layer be inserted, or moved, to below the limit.
        let deepest = p.texture_sets[0].locate(paint).expect("paint").0;
        let extra = LayerId(p.allocate_id());
        let nested = Layer::group(
            extra,
            "Group",
            vec![Layer::paint(LayerId(p.allocate_id()), "P")],
        );
        assert_eq!(
            p.apply(Command::InsertLayer {
                set,
                parent: deepest,
                index: 0,
                layer: nested.clone(),
            })
            .map(|_| ()),
            Err(DocError::TooDeep)
        );
        let (remove_nested, _) = p
            .apply(Command::InsertLayer {
                set,
                parent: None,
                index: 0,
                layer: nested,
            })
            .expect("at the top level");
        assert_eq!(
            p.apply(Command::MoveLayer {
                set,
                layer: extra,
                parent: deepest,
                to_index: 0,
            })
            .map(|_| ()),
            Err(DocError::TooDeep)
        );
        p.validate().expect("still valid");
        p.apply(remove_nested).expect("removed again");
        // Undoing all of it leaves the one paint layer.
        while h.undo(&mut p).expect("undo").is_some() {}
        assert_eq!(p.texture_sets[0].height(), 0);
    }

    #[test]
    fn batches_are_one_step_and_atomic() {
        let mut p = project();
        let before = p.clone();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let paint = p.texture_sets[0].layers[0].id;
        let gid = LayerId(p.allocate_id());
        let group = Command::Batch(vec![
            Command::InsertLayer {
                set,
                parent: None,
                index: 1,
                layer: Layer::group(gid, "G", Vec::new()),
            },
            Command::MoveLayer {
                set,
                layer: paint,
                parent: Some(gid),
                to_index: 0,
            },
        ]);
        h.execute(&mut p, "Group", group).expect("group");
        assert_eq!(p.texture_sets[0].locate(paint), Some((Some(gid), 0)));
        h.undo(&mut p).expect("undo");
        assert_eq!(
            Project {
                next_id: before.next_id,
                ..p.clone()
            },
            before
        );
        // A failing batch leaves nothing behind.
        let snapshot = p.clone();
        let bad = Command::Batch(vec![
            Command::InsertLayer {
                set,
                parent: None,
                index: 0,
                layer: Layer::paint(LayerId(p.next_id - 1), "X"),
            },
            Command::RemoveLayer {
                set,
                layer: LayerId(9999),
            },
        ]);
        assert!(p.apply(bad).is_err());
        assert_eq!(p, snapshot);
    }

    #[test]
    fn groups_masks_and_moves_are_undoable() {
        use crate::{Mask, MaskBase, MaskEffect, StrokeTarget};
        let mut p = project();
        let original = p.clone();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let paint = p.texture_sets[0].layers[0].id;
        let gid = LayerId(p.allocate_id());
        h.execute(
            &mut p,
            "Group",
            Command::InsertLayer {
                set,
                parent: None,
                index: 1,
                layer: Layer::group(gid, "Group", Vec::new()),
            },
        )
        .expect("group");
        // Move the paint layer into the group.
        h.execute(
            &mut p,
            "Move",
            Command::MoveLayer {
                set,
                layer: paint,
                parent: Some(gid),
                to_index: 0,
            },
        )
        .expect("move");
        assert_eq!(p.texture_sets[0].locate(paint), Some((Some(gid), 0)));
        // A group cannot be moved into itself or anything inside it; layers only go into groups.
        assert_eq!(
            p.apply(Command::MoveLayer {
                set,
                layer: gid,
                parent: Some(paint),
                to_index: 0
            })
            .map(|_| ()),
            Err(DocError::Cycle)
        );
        let lone = LayerId(p.allocate_id());
        h.execute(
            &mut p,
            "Layer",
            Command::InsertLayer {
                set,
                parent: None,
                index: 0,
                layer: Layer::paint(lone, "Lone"),
            },
        )
        .expect("layer");
        assert_eq!(
            p.apply(Command::MoveLayer {
                set,
                layer: lone,
                parent: Some(paint),
                to_index: 0
            })
            .map(|_| ()),
            Err(DocError::NotAGroup(paint))
        );
        assert_eq!(
            p.apply(Command::MoveLayer {
                set,
                layer: gid,
                parent: Some(gid),
                to_index: 0
            })
            .map(|_| ()),
            Err(DocError::Cycle)
        );
        // Mask with a paint effect, then a mask stroke.
        let effect = LayerId(p.allocate_id());
        let mask = Mask {
            effects: vec![MaskEffect::paint(effect)],
            ..Mask::new(MaskBase::Black)
        };
        h.execute(
            &mut p,
            "Add mask",
            Command::SetLayerMask {
                set,
                layer: paint,
                mask: Some(mask),
            },
        )
        .expect("mask");
        h.execute(
            &mut p,
            "Mask stroke",
            Command::AddStroke {
                set,
                layer: paint,
                target: StrokeTarget::MaskEffect(effect),
                stroke: stroke(0.0),
            },
        )
        .expect("mask stroke");
        p.validate().expect("valid");
        while h.undo(&mut p).expect("undo").is_some() {}
        assert_eq!(
            Project {
                next_id: original.next_id,
                ..p.clone()
            },
            original
        );
    }

    #[test]
    fn undo_redo_strokes_and_layers() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;

        h.execute(
            &mut p,
            "Stroke",
            Command::AddStroke {
                set,
                layer,
                target: crate::StrokeTarget::Content,
                stroke: stroke(0.0),
            },
        )
        .expect("stroke");
        h.execute(
            &mut p,
            "Stroke",
            Command::AddStroke {
                set,
                layer,
                target: crate::StrokeTarget::Content,
                stroke: stroke(1.0),
            },
        )
        .expect("stroke");
        let new_id = LayerId(p.allocate_id());
        h.execute(
            &mut p,
            "Add layer",
            Command::InsertLayer {
                set,
                parent: None,
                index: 1,
                layer: Layer::paint(new_id, "Layer 2"),
            },
        )
        .expect("insert");
        h.execute(&mut p, "Remove layer", Command::RemoveLayer { set, layer })
            .expect("remove");
        assert_eq!(p.texture_sets[0].layers.len(), 1);
        let edited = p.clone();

        while h.undo(&mut p).expect("undo").is_some() {}
        // next_id is an allocator, not undoable content.
        assert_eq!(
            Project {
                next_id: original.next_id,
                ..p.clone()
            },
            original
        );
        assert_eq!(strokes(&p), 0);

        while h.redo(&mut p).expect("redo").is_some() {}
        assert_eq!(p, edited);
    }

    #[test]
    fn failed_command_leaves_project_unchanged() {
        let mut p = project();
        let before = p.clone();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let err = h.execute(
            &mut p,
            "Bad",
            Command::RemoveLastStroke {
                set,
                layer: LayerId(999),
                target: crate::StrokeTarget::Content,
            },
        );
        assert!(err.is_err());
        assert_eq!(p, before);
        assert!(h.undo_label().is_none());
    }

    #[test]
    fn merging_collapses_a_drag_into_one_step() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::default();
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;
        for opacity in [0.9, 0.7, 0.5] {
            let mut props = p.texture_sets[0].layers[0].props.clone();
            props.opacity = opacity;
            h.execute_merging(
                &mut p,
                "Opacity",
                Command::SetLayerProps { set, layer, props },
            )
            .expect("props");
        }
        h.seal();
        let mut props = p.texture_sets[0].layers[0].props.clone();
        props.opacity = 0.2;
        h.execute_merging(
            &mut p,
            "Opacity",
            Command::SetLayerProps { set, layer, props },
        )
        .expect("props");
        h.undo(&mut p).expect("undo");
        assert_eq!(p.texture_sets[0].layers[0].props.opacity, 0.5);
        h.undo(&mut p).expect("undo");
        assert_eq!(p, original);
        assert!(h.undo_label().is_none());
    }

    #[test]
    fn dragging_a_value_of_several_layers_is_one_step() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::default();
        let both = |p: &Project, opacity| {
            let set = |k: usize| {
                let s = &p.texture_sets[k];
                let mut props = s.layers[0].props.clone();
                props.opacity = opacity;
                Command::SetLayerProps {
                    set: s.id,
                    layer: s.layers[0].id,
                    props,
                }
            };
            Command::Batch(vec![set(0), set(1)])
        };
        for opacity in [0.9, 0.6, 0.3] {
            let cmd = both(&p, opacity);
            let affected = h.execute_merging(&mut p, "Opacity", cmd).expect("props");
            assert_eq!(affected, crate::Affected::Stacks, "two Texture Sets");
        }
        assert_eq!(p.texture_sets[1].layers[0].props.opacity, 0.3);
        h.undo(&mut p).expect("undo");
        assert_eq!(p, original);
        assert!(h.undo_label().is_none());
        h.redo(&mut p).expect("redo");
        assert_eq!(p.texture_sets[0].layers[0].props.opacity, 0.3);
    }

    /// The same kind of edit on another layer, with the first never sealed (a colour picked, a
    /// slider moved with the keyboard): each is its own step, and both can be undone.
    #[test]
    fn merging_never_swallows_an_edit_of_something_else() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::default();
        for k in 0..2 {
            let set = p.texture_sets[k].id;
            let layer = p.texture_sets[k].layers[0].id;
            for opacity in [0.8, 0.4] {
                let mut props = p.texture_sets[k].layers[0].props.clone();
                props.opacity = opacity;
                h.execute_merging(
                    &mut p,
                    "Layer properties",
                    Command::SetLayerProps { set, layer, props },
                )
                .expect("props");
            }
        }
        // Another value of the first Texture Set under the same label.
        let set = p.texture_sets[0].id;
        h.execute_merging(
            &mut p,
            "Layer properties",
            Command::SetHeightScale { set, scale: 2.0 },
        )
        .expect("height");
        assert_eq!(p.texture_sets[0].height_scale, 2.0);
        h.undo(&mut p).expect("undo");
        assert_eq!(
            p.texture_sets[0].height_scale,
            original.texture_sets[0].height_scale
        );
        assert_eq!(p.texture_sets[1].layers[0].props.opacity, 0.4);
        h.undo(&mut p).expect("undo");
        assert_eq!(p.texture_sets[1].layers[0].props.opacity, 1.0);
        assert_eq!(p.texture_sets[0].layers[0].props.opacity, 0.4);
        h.undo(&mut p).expect("undo");
        assert_eq!(p, original);
        assert!(h.undo_label().is_none());
    }

    #[test]
    fn history_is_bounded() {
        let mut p = project();
        let mut h = History::new(3);
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;
        for i in 0..5 {
            h.execute(
                &mut p,
                "Stroke",
                Command::AddStroke {
                    set,
                    layer,
                    target: crate::StrokeTarget::Content,
                    stroke: stroke(i as f32),
                },
            )
            .expect("stroke");
        }
        let mut undone = 0;
        while h.undo(&mut p).expect("undo").is_some() {
            undone += 1;
        }
        assert_eq!(undone, 3);
        assert_eq!(strokes(&p), 2);
    }

    fn scale(h: &mut History, p: &mut Project, scale: f32) {
        let set = p.texture_sets[0].id;
        h.execute(p, "Height", Command::SetHeightScale { set, scale })
            .expect("height");
    }

    #[test]
    fn steps_put_together_are_undone_and_redone_as_one() {
        let mut p = project();
        let mut h = History::default();
        scale(&mut h, &mut p, 2.0);
        let before = p.clone();
        h.begin_group();
        assert_eq!(h.group_start(), Some(1));
        for v in [3.0, 4.0, 5.0] {
            scale(&mut h, &mut p, v);
        }
        assert!(h.end_group("Plugin", false));
        assert_eq!((h.undo_label(), h.group_start()), (Some("Plugin"), None));
        let after = p.clone();
        h.undo(&mut p).expect("undo");
        assert_eq!((&p, h.undo_label()), (&before, Some("Height")));
        h.redo(&mut p).expect("redo");
        assert_eq!(p, after);
        // What goes on with it (a slider that is dragged) is of the same step.
        h.begin_group();
        scale(&mut h, &mut p, 6.0);
        assert!(h.end_group("Plugin", true));
        h.undo(&mut p).expect("undo");
        assert_eq!(p, before);
        // Nothing done is no step, and one that was not begun has no end.
        h.begin_group();
        assert!(!h.end_group("Nothing", false));
        assert!(!h.end_group("Nothing", false));
        assert_eq!(h.undo_label(), Some("Height"));
    }

    /// The limit is on steps the user sees: one of many parts stays whole.
    #[test]
    fn steps_put_together_outlast_the_limit() {
        for earlier in 0..4 {
            let mut p = project();
            let mut h = History::new(3);
            for i in 0..earlier {
                scale(&mut h, &mut p, 2.0 + i as f32);
            }
            let before = p.clone();
            h.begin_group();
            for i in 0..10 {
                scale(&mut h, &mut p, 1.0 + i as f32 * 0.1);
            }
            assert!(h.end_group("Plugin", false), "{earlier} earlier");
            h.undo(&mut p).expect("undo");
            assert_eq!(p, before, "{earlier} earlier");
        }
    }
}
