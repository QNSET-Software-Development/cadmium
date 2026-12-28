"""Drive Cadmium from Python: open meshes and projects, apply smart materials, bake mesh maps
and export textures, headless.

    import cadmium

    with cadmium.Cadmium() as cad:
        cad.open("crate.glb", resolution=2048)
        cad.insert_smart_material("Rusty Iron")
        cad.bake()
        report = cad.export("out/textures", preset="Unreal Engine (packed)")
        cad.save("crate.cdproj")

The module starts ``cadmium --serve`` and speaks its JSON-lines protocol (one request per line
on stdin, one reply per line on stdout; see ``crates/core/src/script.rs``). It finds the
executable through the ``exe`` argument, the ``CADMIUM_EXE`` environment variable, ``PATH``, or
the repository's ``target/release`` (then ``target/debug``) folder.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

__all__ = ["Cadmium", "CadmiumError", "find_executable", "PROTOCOL"]

#: The protocol version this module speaks.
PROTOCOL = 1

PathLike = Union[str, os.PathLike]
SetRef = Union[int, str, None]
LayerRef = Union[int, str]
GraphRef = Union[int, str]


def _picture(t: Any, key: str = "texture") -> Any:
    """A picture (or a dict that has one as ``key``) with its file's path as text."""
    if isinstance(t, dict):
        return {**t, key: str(t[key])} if isinstance(t.get(key), os.PathLike) else t
    return str(t) if isinstance(t, os.PathLike) else t


def _pictures(textures: Optional[dict]) -> Optional[dict]:
    """A fill's pictures with their files' paths as text."""
    if textures is None:
        return None
    return {channel: _picture(t) for channel, t in textures.items()}


#: The default of a parameter ``None`` means something for.
_KEEP: Any = object()


class CadmiumError(RuntimeError):
    """A command failed; the message is Cadmium's."""


def find_executable(exe: Optional[PathLike] = None) -> Path:
    """The Cadmium executable to start."""
    candidates = []
    if exe:
        candidates.append(Path(exe))
    if os.environ.get("CADMIUM_EXE"):
        candidates.append(Path(os.environ["CADMIUM_EXE"]))
    on_path = shutil.which("cadmium")
    if on_path:
        candidates.append(Path(on_path))
    repo = Path(__file__).resolve().parents[2]
    name = "cadmium.exe" if os.name == "nt" else "cadmium"
    candidates += [repo / "target" / "release" / name, repo / "target" / "debug" / name]
    for c in candidates:
        if c.is_file():
            return c
    raise CadmiumError(
        "Cadmium executable not found: build it (cargo build -p cadmium-app --release), "
        "or set CADMIUM_EXE"
    )


class Cadmium:
    """A headless Cadmium session. Use as a context manager, or call :meth:`close`."""

    def __init__(
        self,
        exe: Optional[PathLike] = None,
        log: Optional[PathLike] = None,
        on_event: Optional[Callable[[dict], None]] = None,
    ):
        """Starts ``cadmium --serve``. Its log goes to ``log`` (a file) or to this process's
        standard error. ``on_event`` is called with each event the session sends once
        :meth:`subscribe` has asked for some."""
        self.on_event = on_event
        self.exe = find_executable(exe)
        self._log = open(log, "w", encoding="utf-8") if log else None
        self._proc = subprocess.Popen(
            [str(self.exe), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._next_id = 0
        version = self.version()
        if version.get("protocol") != PROTOCOL:
            self.close()
            raise CadmiumError(
                f"Cadmium speaks protocol {version.get('protocol')}, this module {PROTOCOL}"
            )

    # ----- Protocol ---------------------------------------------------------------------------

    def call(self, method: str, **params: Any) -> Any:
        """Sends one command and returns its result (raises :class:`CadmiumError` on errors).
        Parameters that are ``None`` are left out."""
        return self._send(method, {k: v for k, v in params.items() if v is not None})

    def _send(self, method: str, params: dict) -> Any:
        """Sends one command with exactly ``params`` (a ``None`` goes as JSON ``null``)."""
        if self._proc.poll() is not None:
            raise CadmiumError("the Cadmium process has ended")
        self._next_id += 1
        request = {"id": self._next_id, "method": method, "params": params}
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise CadmiumError(
                    f"Cadmium exited (code {self._proc.wait()}) during \u201c{method}\u201d"
                )
            reply = json.loads(line)
            if "event" not in reply:
                break
            # Events come before the reply of the command they happened in.
            if self.on_event is not None:
                self.on_event(reply)
        if reply.get("id") != self._next_id:
            raise CadmiumError(f"reply out of order: {reply}")
        if "error" in reply:
            raise CadmiumError(reply["error"])
        return reply.get("result")

    def close(self) -> None:
        """Ends the session (unsaved changes are lost)."""
        if self._proc.poll() is None:
            try:
                self.call("quit")
            except (CadmiumError, OSError):
                pass
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        for pipe in (self._proc.stdin, self._proc.stdout):
            if pipe:
                pipe.close()
        if self._log:
            self._log.close()
            self._log = None

    def __enter__(self) -> "Cadmium":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ----- Commands ---------------------------------------------------------------------------

    def subscribe(self, *events: str) -> list:
        """Asks for events, given to ``on_event`` as dicts while a command runs:

        - ``"log"``: what the session reports, ``{"event": "log", "level": "info" |
          "success" | "warning" | "error", "text": ...}``;
        - ``"progress"``: a running job, ``{"event": "progress", "label": ..., "stage": ...,
          "fraction": 0-1 or None}``;
        - what a command did to the project: ``"opened"`` (``name``, ``path``,
          ``texture_sets``), ``"changed"`` (``by``: the command; ``texture_set``),
          ``"baked"`` (``texture_sets``), ``"saved"`` (``path``) and ``"exported"``
          (``folder``, ``files``, ``manifest``).

        Each call replaces the last; with no events, none are sent. Returns what is sent."""
        return self.call("subscribe", events=list(events))

    def version(self) -> dict:
        """Cadmium and protocol versions, and whether the GPU is used."""
        return self.call("version")

    def help(self) -> list:
        """Every command and its parameters."""
        return self.call("help")

    def open(
        self, path: PathLike, resolution: Optional[int] = None, uvs: Optional[str] = None
    ) -> dict:
        """Opens a mesh (glTF/GLB, FBX, USD or OBJ: a new project) or a ``.cdproj`` project, or
        a demo mesh (``"fixture:cube"``). ``resolution`` is the new project's Texture Set
        resolution, a power of two from 64 to 8192 (2048 if not given; it does not carry over to
        later calls). ``uvs`` says how a mesh's UVs outside the 0-1 square are read: ``"fold"``
        moves every triangle into the square (for textures that repeat and shells parked
        outside it), ``"udim"`` makes each square a UDIM tile; by default a layout that looks
        tiled is folded and any other is read as UDIM tiles. Returns :meth:`info`."""
        return self.call("open", path=str(path), resolution=resolution, uvs=uvs)

    def save(self, path: Optional[PathLike] = None) -> str:
        """Saves the project (to ``path``, or where it was opened from); returns the path."""
        return self.call("save", path=str(path) if path else None)

    def info(self) -> dict:
        """The open project: its Texture Sets with their resolution (per UDIM tile), UDIM tiles
        (empty for the 0-1 tile only), channels and layers."""
        return self.call("info")

    def set_resolution(
        self, resolution: Union[int, Sequence[int]], set: SetRef = None
    ) -> dict:
        """Rebuilds a Texture Set (index or material name; default: the selected one) at another
        resolution: one number for a square, or a width and a height (powers of two, such as
        ``(2048, 512)``). :meth:`info` gives it back the same way."""
        if not isinstance(resolution, int):
            resolution = [int(v) for v in resolution]
        return self.call("set_resolution", set=set, resolution=resolution)

    def set_tile_resolution(self, tile: int, resolution: int, set: SetRef = None) -> dict:
        """Paints one UDIM tile of a Texture Set at its resolution (along the longer side) or a
        halving of it."""
        return self.call("set_tile_resolution", set=set, tile=tile, resolution=resolution)

    def uv_layout(self, set: SetRef = None) -> list:
        """What the UV layout of a Texture Set (default: of all) is like: a dict for each, with
        ``islands``, ``tiles``, ``filled``, ``overlapping``, ``stretch`` and ``mean_stretch``
        (shares), ``texels_per_cm``, ``resolution``, ``made`` (the UVs were made by Cadmium) and
        ``file_has_uvs``."""
        return self.call("uv_layout", set=set)

    def unwrap(
        self,
        set: SetRef = None,
        seams: Optional[str] = None,
        crease: Optional[float] = None,
        hard_edges: Optional[bool] = None,
        stretch: Optional[float] = None,
        areas: Optional[float] = None,
        facing: Optional[str] = None,
        straighten: Optional[float] = None,
        margin: Optional[float] = None,
        tiles: Optional[int] = None,
        even: Optional[bool] = None,
        stacked: Optional[bool] = None,
    ) -> list:
        """Makes new UVs for a Texture Set (default: all). What is painted stays where it is on
        the model; mesh maps are baked again.

        ``seams`` are ``"automatic"``, ``"hard_surface"`` (every edge sharper than ``crease``
        degrees, and with ``hard_edges`` where the shading breaks), ``"organic"`` (as few as
        possible), ``"marked"`` (those of :meth:`mark_seams` alone; the others cut there, too) or
        ``"keep"`` (the islands there are, laid flat again). ``stretch`` is how far
        off lengths may be (0.25: a quarter), ``areas`` whether what is left goes into angles (1)
        or areas (0). Islands lie ``"straight"``, ``"up"`` (the model's up is the picture's) or
        ``"any"`` way; borders within ``straighten`` degrees of straight are made straight.
        ``margin`` is in texels, ``tiles`` the most UDIM tiles to use, ``even`` gives everything
        the same density, and ``stacked`` keeps islands that overlap together.
        Returns :meth:`uv_layout`."""
        return self.call(
            "unwrap",
            set=set,
            seams=seams,
            crease=crease,
            hard_edges=hard_edges,
            stretch=stretch,
            areas=areas,
            facing=facing,
            straighten=straighten,
            margin=margin,
            tiles=tiles,
            even=even,
            stacked=stacked,
        )

    def pack_uvs(
        self,
        set: SetRef = None,
        facing: Optional[str] = None,
        margin: Optional[float] = None,
        tiles: Optional[int] = None,
        even: Optional[bool] = None,
        stacked: Optional[bool] = None,
    ) -> list:
        """Packs the islands of a Texture Set (default: of all) again, in the shapes they have.
        The parameters are those of :meth:`unwrap`."""
        return self.call(
            "pack_uvs",
            set=set,
            facing=facing,
            margin=margin,
            tiles=tiles,
            even=even,
            stacked=stacked,
        )

    def import_mesh_maps(
        self,
        files: Sequence[PathLike],
        map: Optional[str] = None,
        directx: Optional[bool] = None,
        set: SetRef = None,
    ) -> dict:
        """Uses mesh maps that were baked elsewhere, for the UVs the model has, in place of those
        :meth:`bake` makes.

        Which map each file is, its name says (``body_ao.png``), or ``map``: ``"normal"``,
        ``"world_normal"``, ``"position"``, ``"height"``, ``"id"``, ``"ao"``, ``"curvature"``,
        ``"thickness"``, ``"opacity"`` or ``"bent_normal"``. ``directx`` normal maps have their green
        the other way round. Of a UDIM set one file is enough. With ``map`` and no files the map is
        let go again. Returns the maps from elsewhere, with their pictures' names."""
        return self.call(
            "import_mesh_maps",
            files=[os.fspath(f) for f in files],
            map=map,
            directx=directx,
            set=set,
        )

    def presets(
        self,
        kind: Optional[str] = None,
        use: Optional[str] = None,
        save: Optional[str] = None,
        delete: Optional[str] = None,
    ) -> dict:
        """The presets of the 3D view's ``"light"`` and ``"effects"`` and of the active Texture Set's
        ``"bake"`` settings: their names, and which one everything is set as. With a ``kind``, uses the
        preset called ``use``, keeps the settings as they are as ``save``, or deletes one of the user's
        own."""
        return self.call("presets", kind=kind, use=use, save=save, delete=delete)

    def mark_seams(
        self,
        along: Optional[str] = None,
        rays: Optional[Sequence[Sequence[float]]] = None,
        uvs: Optional[Sequence[Sequence[float]]] = None,
        set: SetRef = None,
        loops: Optional[bool] = None,
        way: Optional[bool] = None,
        clear: Optional[bool] = None,
        crease: Optional[float] = None,
    ) -> dict:
        """Marks edges of the model as seams: :meth:`unwrap` cuts along them.

        ``along`` marks every ``"sharp"`` edge (from ``crease`` degrees) or the ``"borders"`` of the
        UV islands, or takes all marks away (``"none"``). ``rays`` (``[x, y, z, dx, dy, dz]``) and
        ``uvs`` (of ``set``) mark the edge nearest to where each hits the model; with ``loops`` all
        that goes on from it, with ``way`` the shortest way from the one before. ``clear`` takes marks
        away instead. Returns ``{"marked": how many edges are}``."""
        return self.call(
            "mark_seams",
            along=along,
            rays=rays,
            uvs=uvs,
            set=set,
            loops=loops,
            way=way,
            clear=clear,
            crease=crease,
        )

    def move_islands(self, moves: Sequence[dict], set: SetRef = None) -> list:
        """Moves UV islands by hand: each of ``moves`` is ``{"uv": [u, v]}`` (a point on the
        island) with ``"by": [du, dv]``, ``"turn_deg"`` (to the left) and ``"scale"``. What is painted
        stays where it is on the model. Returns :meth:`uv_layout`."""
        return self.call("move_islands", moves=moves, set=set)

    def restore_uvs(self, set: SetRef = None) -> list:
        """Goes back to the UVs of the mesh's file."""
        return self.call("restore_uvs", set=set)

    def match_density(self, texels_per_cm: float, set: SetRef = None) -> list:
        """Gives a Texture Set (default: all) the resolution nearest to a texel density."""
        return self.call("match_density", texels_per_cm=texels_per_cm, set=set)

    def set_model_size(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        depth: Optional[float] = None,
        unit: Optional[float] = None,
    ) -> dict:
        """Says how large the model really is, in meters: by one of its measures, or by the
        ``unit`` its mesh is in. The mesh stays as it is; pictures placed with a ``real_width``
        keep it. Returns :meth:`info` (``size`` and ``unit``)."""
        return self.call("set_model_size", width=width, height=height, depth=depth, unit=unit)

    def bake(self, objects: Optional[Iterable[str]] = None, everything: bool = False) -> dict:
        """Bakes mesh maps (ambient occlusion, curvature, thickness, ...) for every Texture Set:
        those that would come out different since the last bake (a setting they depend on, the
        meshes or the skew map changed), or all of them with ``everything``. With ``objects``
        (names of the model's objects), only their texels are baked; the rest keep the last bake.
        Returns the ``seconds`` it took and the ``maps`` made, by Texture Set."""
        return self.call(
            "bake",
            objects=list(objects) if objects is not None else None,
            everything=everything or None,
        )

    def set_bake(self, set: SetRef = None, **settings: Any) -> dict:
        """Changes a Texture Set's bake settings (one undo step) and returns them all.

        Any setting by name: ``high_poly`` (mesh paths), ``cage`` (a mesh path, or ``None``),
        ``auto_cage``, ``frontal_distance`` and ``rear_distance`` (fractions of the model
        size), ``ao_rays``, ``ao_distance``, ``thickness_rays``, ``thickness_distance``,
        ``curvature_width``, ``antialiasing`` (1 to 4 samples per side), ``average_normals``,
        ``ignore_backfaces``, ``match_mode`` (``"always"`` or ``"by_name"``), ``low_suffix``,
        ``high_suffix``, ``id_source`` (``"object"``, ``"material"``, ``"vertex_color"``) and
        ``maps``: the maps to bake, as a list (``["normal", "ao", "opacity", "bent_normal"]``;
        also ``world_normal``, ``position``, ``height``, ``id``, ``curvature``,
        ``thickness``) or a dict of switches. For the skew map (see :meth:`skew_map`):
        ``skew_protect_edges`` (keep rays smoothed near hard edges), ``skew_edge_distance``
        (how far, a fraction of the model size), ``skew_edge_contrast`` (0 to 1: how abruptly
        the protection ends) and ``skew_rebake`` (the application bakes again when painting
        the map is done). Relative paths resolve against the working directory."""
        params = {k: v for k, v in settings.items() if v is not None}
        if "cage" in settings:
            params["cage"] = settings["cage"]  # ``cage=None`` removes the cage
        if set is not None:
            params["set"] = set
        return self._send("set_bake", params)

    def smart_materials(self) -> list:
        return self.call("smart_materials")

    def insert_smart_material(self, name: str, set: SetRef = None) -> int:
        """Inserts a smart material (by name, any case); returns the new group's layer id."""
        return self.call("insert_smart_material", name=name, set=set)

    def smart_masks(self) -> list:
        return self.call("smart_masks")

    def brushes(self) -> dict:
        """The brushes of the shelf, built-in and saved: names by group. :meth:`paint` takes
        them by name."""
        return self.call("brushes")

    def apply_smart_mask(self, layer: LayerRef, name: str, set: SetRef = None) -> None:
        """Gives ``layer`` (id or name) a smart mask."""
        self.call("apply_smart_mask", layer=layer, name=name, set=set)

    def library(self) -> dict:
        """The materials and masks of the library, by group."""
        return self.call("library")

    def save_material(
        self,
        layer: LayerRef,
        path: PathLike,
        name: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[str] = None,
        mask: bool = False,
        set: SetRef = None,
    ) -> None:
        """Writes a layer (with ``mask``, only its mask) and the images it uses as a material
        file (``.cdmat``), which the library and :meth:`load_material` take."""
        self.call(
            "save_material",
            layer=layer,
            path=str(path),
            name=name,
            group=group,
            tags=tags,
            mask=mask,
            set=set,
        )

    def load_material(
        self, path: PathLike, layer: Optional[LayerRef] = None, set: SetRef = None
    ) -> int:
        """Inserts the material of a material file; a mask goes on ``layer``. Returns the
        layer's id."""
        return self.call("load_material", path=str(path), layer=layer, set=set)

    def add_layer(
        self,
        kind: str = "paint",
        name: Optional[str] = None,
        set: SetRef = None,
        filter: Optional[str] = None,
        graph: Optional[GraphRef] = None,
    ) -> int:
        """Adds a ``paint``, ``fill``, ``group``, ``filter`` or ``graph`` layer above the selected
        one; returns its id. A filter layer's ``filter`` is ``blur`` (the default), ``sharpen``,
        ``high_pass``, ``levels``, ``color_correction``, ``emboss``, ``bevel``,
        ``gradient_map``, ``height_to_normal`` or ``normal_to_height``. A graph layer shows
        ``graph``: one of the project or a ready-made one (see :meth:`graphs`); :meth:`set_fill`
        sets its parameters."""
        return self.call("add_layer", kind=kind, name=name, set=set, filter=filter, graph=graph)

    def graphs(self) -> dict:
        """The procedural graphs: those of the ``project`` and the ready-made ones
        (``built_in``), each with what it ``gives`` (channels, or a mask), its ``parameters``
        and, in the project, the layers it is ``used_by``."""
        return self.call("graphs")

    def node_kinds(self) -> list:
        """What graphs are built of: every kind of node with its settings, inputs and
        outputs."""
        return self.call("node_kinds")

    def get_graph(self, graph: GraphRef) -> dict:
        """The definition of a graph of the project, or of a ready-made one: a dict with its
        ``name``, ``params`` and ``nodes``, to change and hand to :meth:`set_graph`."""
        return self.call("get_graph", graph=graph)

    def set_graph(
        self,
        definition: Union[Mapping[str, Any], str],
        graph: Optional[GraphRef] = None,
        name: Optional[str] = None,
    ) -> int:
        """Puts a graph in the project (or in the place of ``graph``: what uses it follows) and
        returns its id. ``definition`` is a dict as :meth:`get_graph` gives it, or the name of a
        ready-made graph.

        A node is a dict with an ``id``, its ``kind``, the kind's settings, and ``inputs``: a
        number, a list of three (a linear color), or a wire ``{"node": id, "output": name}``::

            {"name": "Dots", "nodes": [
                {"id": 1, "kind": "shapes", "shape": "circle", "inputs": {"count": 12}},
                {"id": 2, "kind": "output", "channel": "height",
                 "inputs": {"value": {"node": 1, "output": "dome"}}}]}
        """
        if isinstance(definition, str):
            return self.call("set_graph", graph=graph, name=name, **{"from": definition})
        return self.call("set_graph", graph=graph, name=name, definition=dict(definition))

    def set_node(
        self,
        graph: GraphRef,
        node: int,
        inputs: Optional[Mapping[str, Any]] = None,
        settings: Optional[Mapping[str, Any]] = None,
        name: Optional[str] = None,
    ) -> None:
        """Changes one node of a graph: its ``inputs`` by name (a number, ``"#rrggbb"``, a wire
        ``{"node": id, "output": name}``, or ``None`` for the usual value) and the ``settings`` of
        its kind (``seed``, ``style``, ``stops``, ...)."""
        params = dict(graph=graph, node=node, name=name, settings=settings, inputs=inputs)
        self._send("set_node", {k: v for k, v in params.items() if v is not None})

    def remove_graph(self, graph: GraphRef) -> None:
        """Removes a graph that nothing uses."""
        self.call("remove_graph", graph=graph)

    def set_filter(
        self,
        layer: LayerRef,
        set: SetRef = None,
        kind: Optional[str] = None,
        channels: Optional[Iterable[str]] = None,
        **settings: Any,
    ) -> None:
        """Changes a filter layer: its ``kind``, the ``channels`` it changes (names such as
        ``"roughness"`` or ``"Base Color"``) and its settings:

        - ``radius`` (a fraction of the texture width, up to 0.1) for blur, sharpen, high pass
          and emboss (its distance); ``amount`` for sharpen;
        - ``low``/``high``/``gamma`` for levels;
        - ``hue`` (turns), ``saturation``, ``brightness`` and ``contrast`` for color correction;
        - ``angle`` (turns: where the light comes from) and ``strength`` for emboss;
        - ``width`` (or ``radius``) and ``threshold`` (a height, -1 to 1) for bevel;
        - ``stops``, 2 to 4 ``(position, "#rrggbb")`` pairs in order, for gradient map;
        - ``strength`` for height to normal.
        - ``strength`` and ``radius`` (the largest features it gives height) for normal to
          height.

        Switching to a kind that works on other channels (bevel: height; gradient map: color)
        ticks the channels it supports."""
        self.call(
            "set_filter",
            layer=layer,
            set=set,
            kind=kind,
            channels=list(channels) if channels is not None else None,
            **settings,
        )

    def add_anchor(
        self,
        layer: LayerRef,
        target: LayerRef,
        channel: str = "height",
        stack: bool = False,
        blend: Optional[str] = None,
        opacity: Optional[float] = None,
        set: SetRef = None,
    ) -> int:
        """Adds an anchor to ``layer``'s mask (giving it a black mask if it has none): it reads
        ``target``'s painted ``channel``, or with ``stack``, the stack's result just above
        ``target`` (a layer below ``layer``). Returns the effect's id."""
        return self.call(
            "add_anchor",
            layer=layer,
            target=target,
            channel=channel,
            stack=stack,
            blend=blend,
            opacity=opacity,
            set=set,
        )

    def set_layer(
        self,
        layer: LayerRef,
        set: SetRef = None,
        name: Optional[str] = None,
        opacity: Optional[float] = None,
        visible: Optional[bool] = None,
        blend: Optional[str] = None,
        channel: Optional[str] = None,
        locked: Optional[bool] = None,
        color: Optional[str] = None,
    ) -> None:
        """Renames, fades, hides or changes the blend mode (by its label, e.g. "Multiply",
        "Overlay", "Hue", "Color"). A group is "Pass through" unless it is given a mode: then
        the layers in it are put together by themselves, and the result is blended.

        With ``channel`` (``"Roughness"``, ...), ``opacity``, ``visible`` and ``blend`` are for
        that channel alone: the opacity times the layer's, and ``blend="layer"`` to blend as the
        other channels do. A ``locked`` layer cannot be changed until it is unlocked. ``color``
        marks it in the layer list (``"red"``, ``"orange"``, ``"yellow"``, ``"green"``,
        ``"blue"``, ``"purple"``, ``"gray"`` or ``"none"``)."""
        self.call(
            "set_layer",
            layer=layer,
            set=set,
            name=name,
            opacity=opacity,
            visible=visible,
            blend=blend,
            channel=channel,
            locked=locked,
            color=color,
        )

    def limit_layer(
        self,
        layer: LayerRef,
        set: SetRef = None,
        only: Optional[Iterable[str]] = None,
        exclude: Optional[Iterable[str]] = None,
        tiles: Optional[Iterable[int]] = None,
        exclude_tiles: Optional[Iterable[int]] = None,
    ) -> None:
        """Limits a layer to parts of the model: objects of the mesh by name or path
        (``only``), UDIM tiles by number (``tiles``), or everything but some (``exclude``,
        ``exclude_tiles``). With none of them the layer is everywhere again. Rays that paint a
        limited layer pass through the parts it is not on."""
        self.call(
            "limit_layer",
            layer=layer,
            set=set,
            only=list(only) if only is not None else None,
            tiles=list(tiles) if tiles is not None else None,
            except_tiles=list(exclude_tiles) if exclude_tiles is not None else None,
            **({"except": list(exclude)} if exclude is not None else {}),
        )

    def tile_layer(
        self,
        layer: LayerRef,
        size: Optional[int] = None,
        tiled: bool = True,
        set: SetRef = None,
    ) -> None:
        """Makes a fill whose pictures or graph repeat by the UVs a tiled material, with ``size``
        texels to a repeat (128 to 4096 by powers of two; 1024), or with ``tiled=False`` an
        ordinary layer again. The 3D view shows the detail of its tile, and
        :meth:`export` with ``layered=True`` writes it apart."""
        self.call("tile_layer", layer=layer, set=set, size=size, tiled=tiled)

    def copy_layers(
        self,
        layers: Iterable[LayerRef],
        set: SetRef = None,
        to: SetRef = None,
        linked: bool = False,
    ) -> list:
        """Copies layers above themselves, or to the top of Texture Set ``to``, and returns the
        copies' ids. ``linked`` copies follow the originals: their content (and mask, unless
        they are given one) is the original's, painted on the Texture Set they are in; their
        opacity, blending and visibility are their own. A stroke painted on the original goes on
        over every Texture Set that has a linked copy of its layer."""
        return self.call("copy_layers", layers=list(layers), set=set, to=to, linked=linked)

    def unlink_layer(self, layer: LayerRef, set: SetRef = None) -> None:
        """Makes a linked copy a layer of its own, as it is now."""
        self.call("unlink_layer", layer=layer, set=set)

    def group_layers(
        self, layers: Iterable[LayerRef], set: SetRef = None, name: Optional[str] = None
    ) -> int:
        """Puts layers into a new group where the topmost of them was; returns its id."""
        return self.call("group_layers", layers=list(layers), set=set, name=name)

    def move_layer(
        self,
        layer: LayerRef,
        set: SetRef = None,
        into: Optional[LayerRef] = None,
        above: Optional[LayerRef] = None,
        below: Optional[LayerRef] = None,
        top: Optional[bool] = None,
    ) -> None:
        """Moves a layer into a group (on top of what it holds), above or below another layer,
        or to the top of the stack."""
        self.call(
            "move_layer", layer=layer, set=set, into=into, above=above, below=below, top=top
        )

    def flatten(self, layers: Iterable[LayerRef], set: SetRef = None) -> int:
        """Adds a layer of pictures that looks as ``layers`` do together, above them, and hides
        them (they are kept); returns its id."""
        return self.call("flatten", layers=list(layers), set=set)

    def export_layers(self, layers: Iterable[LayerRef], folder: Any, set: SetRef = None) -> list:
        """Writes what ``layers`` lay over the others into ``folder`` as PNG files: a picture
        for each channel, with their coverage as its opacity, and the mask of a single layer.
        Returns the files."""
        return self.call("export_layers", layers=list(layers), folder=str(folder), set=set)

    def set_fill(
        self,
        layer: LayerRef,
        set: SetRef = None,
        base_color: Optional[str] = None,
        roughness: Optional[float] = None,
        metallic: Optional[float] = None,
        height: Optional[float] = None,
        emissive: Optional[str] = None,
        ambient_occlusion: Optional[float] = None,
        channel_opacity: Optional[float] = None,
        clear: Optional[Iterable[str]] = None,
        textures: Optional[dict] = None,
        placement: Optional[dict] = None,
        shape: Any = _KEEP,
        warp: Optional[dict] = None,
        values: Optional[Mapping[str, Union[float, str]]] = None,
        graph: Any = _KEEP,
        graph_values: Optional[Mapping[str, Any]] = None,
        graph_seed: Optional[int] = None,
    ) -> None:
        """Sets a fill layer's values: ``base_color`` and ``emissive`` are ``"#rrggbb"``
        (sRGB), ``height`` runs from -1 to 1, the others from 0 to 1 (``channel_opacity`` is
        the opacity channel, not the layer's opacity). ``clear`` names channels the fill no
        longer gives a value, leaving them to the layers below. ``values`` gives any channel a
        value by its name: ``{"Coat": 1.0, "Coat Color": "#ff8800"}``.

        ``textures`` gives channels a picture instead: a dict by channel name of an image file,
        the name of an image the project has, or a built-in texture (``"canvas"``,
        ``"wood grain"``, ``"concrete"``, ``"leather"``, ...); or of a dict with ``texture`` and
        any of ``component`` (``"color"``, ``"red"``, ``"green"``, ``"blue"``, ``"alpha"``),
        ``low`` and ``high`` (what black and white stand for: numbers, or colors for a gray
        texture in a color channel), ``invert``, and for normal maps ``strength`` and
        ``directx`` (green points down). ``None`` takes a channel's picture away.

        ``placement`` says where they all lie: a dict of ``projection`` (``"uv"``,
        ``"triplanar"``, ``"planar"``, ``"cylindrical"``, ``"spherical"``, ``"warp"``), ``size`` (of one
        repeat: a share of the UV tile, of a turn around the axis, or of the model's size) or
        ``repeats``, ``stretch``, ``rotation_deg``, ``offset`` (in repeats), ``repeat``
        (``"tile"``, ``"mirror"``, ``"once"``), ``center`` (from the model's middle, in model
        sizes), ``turn_deg`` (about x, y and z), ``blend`` (triplanar), ``max_angle_deg`` and
        ``depth`` (planar).

        ``graph`` is a procedural graph (of the project, or a ready-made one: see
        :meth:`graphs`) that gives the channels it has outputs for; ``None`` takes it away.
        ``graph_values`` sets its parameters (numbers, or ``"#rrggbb"``; ``None``: as it comes)
        and ``graph_seed`` its randomness. It lies where ``placement`` says.

        ``shape`` is a picture that cuts the whole layer out, as a decal is (an image by its
        transparency, a built-in one by its brightness); ``None`` takes it away.

        ``warp`` sets the grid of a picture with the projection ``"warp"``: a dict of ``columns``
        and ``rows`` (1 to 16), ``fit`` (``"wrap"`` along the surface, ``"project"`` straight onto
        it, ``"flat"``), ``size`` (width and height in model sizes), ``depth`` (how far from the
        grid the surface takes the picture; 0: by itself), ``lay`` (``True`` puts its points back
        on the surface) and ``points``: a list of dicts with ``column`` and ``row`` (from the
        picture's lower left) and where the point goes, ``ray`` (where that meets the model) or
        ``at`` (a place given as ``center`` is), with its ``normal``."""
        params = dict(
            layer=layer,
            set=set,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            height=height,
            emissive=emissive,
            ambient_occlusion=ambient_occlusion,
            channel_opacity=channel_opacity,
            clear=list(clear) if clear is not None else None,
            textures=_pictures(textures),
            placement=placement,
            warp=warp,
            values=dict(values) if values is not None else None,
        )
        params = {k: v for k, v in params.items() if v is not None}
        if graph_values is not None:
            params["graph_values"] = dict(graph_values)
        if graph_seed is not None:
            params["graph_seed"] = graph_seed
        if graph is not _KEEP:
            params["graph"] = graph
        if shape is not _KEEP:
            params["shape"] = _picture(shape)
        self._send("set_fill", params)

    def add_decal(
        self,
        image: Optional[PathLike] = None,
        text: Optional[str] = None,
        ray: Optional[Sequence[float]] = None,
        uv: Optional[Sequence[float]] = None,
        size: Optional[float] = None,
        up: Optional[Sequence[float]] = None,
        turn: Optional[float] = None,
        colors: Optional[bool] = None,
        base_color: Optional[str] = None,
        roughness: Optional[float] = None,
        metallic: Optional[float] = None,
        height: Optional[float] = None,
        emissive: Optional[str] = None,
        ambient_occlusion: Optional[float] = None,
        channel_opacity: Optional[float] = None,
        font: Optional[str] = None,
        weight: Optional[int] = None,
        italic: Optional[bool] = None,
        align: Optional[str] = None,
        letter_spacing: Optional[float] = None,
        line_spacing: Optional[float] = None,
        outline: Optional[float] = None,
        placement: Optional[dict] = None,
        warp: Optional[dict] = None,
        name: Optional[str] = None,
        set: SetRef = None,
        values: Optional[Mapping[str, Union[float, str]]] = None,
    ) -> int:
        """Puts a picture or a text on the model, as a layer of its own that is only where the
        picture is; returns the layer's id.

        ``image`` is a file (PNG, JPEG, SVG, ...) or the name of an image the project has;
        ``text`` is what a text says (it may have several lines), set as :meth:`set_text` sets it.
        It goes where ``ray`` (``(ox, oy, oz, dx, dy, dz)``) meets the model or where ``uv`` lies,
        ``size`` wide (a share of the model's size, 0.25), with its top toward ``up``
        (``(0, 1, 0)``), turned ``turn`` degrees.

        An image paints its own colors; with ``colors=False`` it only gives the shape, as a text
        does, and the layer paints ``base_color`` (``"#rrggbb"``). ``roughness``, ``metallic``,
        ``height``, ``emissive``, ``ambient_occlusion`` and ``channel_opacity`` are painted as
        well when they are given. ``placement`` and ``warp`` are those of :meth:`set_fill`:
        ``warp={}`` stretches it over the surface as a sticker is, round corners."""
        return self.call(
            "add_decal",
            image=str(image) if image is not None else None,
            text=text,
            ray=list(ray) if ray is not None else None,
            uv=list(uv) if uv is not None else None,
            size=size,
            up=list(up) if up is not None else None,
            turn=turn,
            colors=colors,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            height=height,
            emissive=emissive,
            ambient_occlusion=ambient_occlusion,
            channel_opacity=channel_opacity,
            values=dict(values) if values is not None else None,
            font=font,
            weight=weight,
            italic=italic,
            align=align,
            letter_spacing=letter_spacing,
            line_spacing=line_spacing,
            outline=outline,
            placement=placement,
            warp=warp,
            name=name,
            set=set,
        )

    def set_text(
        self,
        layer: LayerRef,
        text: Optional[str] = None,
        path: Optional[int] = None,
        font: Optional[str] = None,
        weight: Optional[int] = None,
        italic: Optional[bool] = None,
        align: Optional[str] = None,
        letter_spacing: Optional[float] = None,
        line_spacing: Optional[float] = None,
        outline: Optional[float] = None,
        set: SetRef = None,
    ) -> None:
        """Changes the text of a layer (or, with ``path``, of the ribbon along that path of a
        paint layer): what it says, its ``font`` (see :meth:`fonts`), ``weight`` (100 to 950) and
        ``italic``, how its lines ``align`` (``"left"``, ``"center"``, ``"right"``), and in
        heights of the type its ``letter_spacing``, ``line_spacing`` and ``outline`` (0: solid
        letters). Its letters keep their size on the model."""
        self.call(
            "set_text",
            layer=layer,
            text=text,
            path=path,
            font=font,
            weight=weight,
            italic=italic,
            align=align,
            letter_spacing=letter_spacing,
            line_spacing=line_spacing,
            outline=outline,
            set=set,
        )

    def fonts(self) -> dict:
        """The fonts text can be set in, by name, each with its styles."""
        return self.call("fonts")

    def import_material(
        self,
        files: Iterable[PathLike],
        set: SetRef = None,
        name: Optional[str] = None,
        placement: Optional[dict] = None,
    ) -> dict:
        """Adds a fill layer made of a material's image files, each by what its name says it
        holds (``..._Color``, ``_Roughness``, ``_Metallic``, ``_Normal`` or ``_NormalDX``,
        ``_Height``, ``_AO``, ``_Opacity``, ``_Emissive``, ``_ORM`` and the like). Returns the
        ``layer``'s id, its ``name``, its ``channels`` and the files ``left_out``."""
        return self.call(
            "import_material",
            files=[str(f) for f in files],
            set=set,
            name=name,
            placement=placement,
        )

    def add_channel(self, name: str = "", color: bool = False, set: SetRef = None) -> str:
        """Gives a Texture Set a channel of the project's own, called ``name``: of one value, or a
        color (four of each at most). The surface makes nothing of it: it is painted, filled and
        masked like the others and exported under its name, for what reads it in a game. Returns the
        name every project knows it by (``custom_1``, ``custom_color_1``, ...), which commands take
        as well as ``name``."""
        return self.call("add_channel", name=name, kind="color" if color else "value", set=set)

    def name_channel(self, channel: str, name: str = "") -> None:
        """Calls one of the project's own channels something else (or nothing)."""
        self.call("name_channel", channel=channel, name=name)

    def remove_channel(self, channel: str) -> None:
        """Takes one of the project's own channels out of every Texture Set."""
        self.call("remove_channel", channel=channel)

    def set_channels(self, channels: Iterable[str], set: SetRef = None) -> None:
        """The channels a Texture Set has: ``"Base Color"``, ``"Metallic"``, ``"Roughness"``,
        ``"Normal"``, ``"Height"``, ``"Ambient Occlusion"``, ``"Opacity"``, ``"Emissive"``, and
        OpenPBR's others: ``"Specular Level"``, ``"Specular Color"``, ``"Anisotropy"``,
        ``"Anisotropy Angle"``, ``"Coat"``, ``"Coat Color"``, ``"Coat Roughness"``, ``"Fuzz"``,
        ``"Fuzz Color"``, ``"Fuzz Roughness"``, ``"Subsurface"``, ``"Subsurface Color"``,
        ``"Transmission"``, ``"Transmission Color"``, ``"Thin Film"``,
        ``"Thin Film Thickness"``."""
        self.call("set_channels", channels=list(channels), set=set)

    def set_surface(self, set: SetRef = None, reset: bool = False, **settings: Any) -> dict:
        """What a Texture Set's surface is like all over, beside its channels (OpenPBR 1.1), and
        returns all of it: ``ior``, ``diffuse_roughness``, ``emission``, ``opacity``
        (``"blend"``, ``"cutout"``, ``"ignore"``) and ``cutoff``, ``coat_ior``,
        ``coat_darkening``, ``coat_relief``, ``subsurface_radius`` (cm),
        ``subsurface_radius_scale``, ``subsurface_anisotropy``, ``transmission_depth`` (cm),
        ``transmission_scatter``, ``transmission_scatter_anisotropy``, ``dispersion``,
        ``abbe_number``, ``thin_walled``, ``thin_film_ior``, ``displacement`` (how far a height
        of 1 lifts the surface, as a share of the model's size)."""
        return self.call("set_surface", set=set, reset=reset or None, **settings)

    def set_view(self, reset: bool = False, **settings: Any) -> dict:
        """How the 3D view is lit and shown, and returns all of it: ``mode`` (``"Material"``, a
        channel such as ``"Roughness"``, or a baked map: ``"Curvature (baked)"``), ``exposure``,
        ``environment`` (its brightness), and dicts for ``light`` (``environment`` by name,
        ``rotation``, ``shadows``, ``backdrop``, ...), ``wire``, ``effects`` (``on``, and
        ``bloom``, ``glare``, ``focus``, ``color``, ``vignette``, ``fringe``, ``distortion``,
        ``sharpen``, ``grain``, each a dict with ``on``), ``display`` (``transform``:
        ``"film"``, ``"standard"``, ``"aces"``, ``"agx"``, ``"neutral"``, or ``"table"`` for the
        ``display`` and ``view`` of an OpenColorIO configuration, or a LUT, in ``file``) and
        ``shape`` (``on``:
        height is shown as shape, on a mesh as fine as ``detail`` says: ``"low"``, ``"medium"``,
        ``"high"``, ``"highest"``). What is not named stays as it is."""
        return self.call("set_view", reset=reset or None, **settings)

    def render(
        self,
        path: PathLike,
        width: int = 1280,
        height: int = 800,
        camera: Union[str, dict, None] = None,
        transparent: bool = False,
        quality: Optional[float] = None,
        samples: Optional[int] = None,
        bounces: Optional[int] = None,
        processor: Optional[bool] = None,
        denoise: Optional[bool] = None,
    ) -> dict:
        """Draws a picture of the 3D view into a file (``.png``, ``.jpg``, ``.tif``, ``.tga``),
        from ``camera``: a camera of the project by name, or a dict of ``eye``, ``target`` and
        ``fov``. ``transparent`` leaves out what is behind the model. With ``samples`` it is path
        traced, with that many paths through each pixel (64 for a look, 1024 for a clean picture)
        of up to ``bounces`` bounces, on the graphics card or, with ``processor=True``, the
        processor; ``denoise=True`` takes the noise that is left out of it."""
        return self.call(
            "render",
            path=str(path),
            width=width,
            height=height,
            camera=camera,
            transparent=transparent or None,
            quality=quality,
            samples=samples,
            bounces=bounces,
            processor=processor,
            denoise=denoise,
        )

    def hide(
        self, sets: Optional[Iterable[str]] = None, objects: Optional[Iterable[str]] = None
    ) -> None:
        """Hides Texture Sets and objects of the mesh, by name (objects also by path). Rays pass
        through what is hidden, and strokes painted meanwhile leave it alone, for good."""
        self.call(
            "hide",
            sets=list(sets) if sets is not None else None,
            objects=list(objects) if objects is not None else None,
        )

    def show(
        self,
        sets: Optional[Iterable[str]] = None,
        objects: Optional[Iterable[str]] = None,
        only: Optional[bool] = None,
    ) -> None:
        """Shows parts again: everything when none is named; with ``only``, these and no others
        of their kind."""
        self.call(
            "show",
            sets=list(sets) if sets is not None else None,
            objects=list(objects) if objects is not None else None,
            only=only,
        )

    def add_camera(
        self,
        eye: Sequence[float],
        target: Sequence[float],
        name: Optional[str] = None,
        fov: Optional[float] = None,
        height: Optional[float] = None,
    ) -> str:
        """Keeps a camera in the project and returns its name. ``fov`` is in degrees;
        ``height`` (world units shown) makes it one without perspective."""
        return self.call(
            "add_camera",
            eye=list(eye),
            target=list(target),
            name=name,
            fov=fov,
            height=height,
        )

    def delete_camera(self, name: str) -> None:
        """Deletes one of the project's cameras."""
        self.call("delete_camera", name=name)

    def paint(
        self,
        layer: LayerRef,
        rays: Optional[Iterable[Sequence[float]]] = None,
        uvs: Optional[Iterable[Sequence[float]]] = None,
        set: SetRef = None,
        mask: Union[bool, LayerRef, None] = None,
        tool: Optional[str] = None,
        size: Optional[float] = None,
        radius: Optional[float] = None,
        hardness: Optional[float] = None,
        flow: Optional[float] = None,
        opacity: Optional[float] = None,
        spacing: Optional[float] = None,
        base_color: Optional[str] = None,
        roughness: Optional[float] = None,
        metallic: Optional[float] = None,
        height: Optional[float] = None,
        emissive: Optional[str] = None,
        value: Optional[float] = None,
        channel_opacity: Optional[float] = None,
        fill: Optional[str] = None,
        path: Optional[bool] = None,
        closed: Optional[bool] = None,
        particles: Optional[Union[str, dict]] = None,
        channels: Optional[Iterable[str]] = None,
        source: Optional[Sequence[float]] = None,
        blur: Optional[float] = None,
        sample_all: Optional[bool] = None,
        camera: Optional[dict] = None,
        image: Optional[PathLike] = None,
        image_channel: Optional[str] = None,
        image_center: Optional[Sequence[float]] = None,
        image_size: Optional[float] = None,
        image_rotation: Optional[float] = None,
        image_tile: Optional[bool] = None,
        image_space: Optional[str] = None,
        alpha: Optional[PathLike] = None,
        angle: Optional[float] = None,
        aspect: Optional[float] = None,
        follow_path: Optional[bool] = None,
        size_jitter: Optional[float] = None,
        angle_jitter: Optional[float] = None,
        flow_jitter: Optional[float] = None,
        scatter: Optional[float] = None,
        size_fade_in: Optional[float] = None,
        flow_fade_in: Optional[float] = None,
        size_fade_out: Optional[float] = None,
        opacity_fade_out: Optional[float] = None,
        brush: Optional[str] = None,
        more_alphas: Optional[Iterable[PathLike]] = None,
        grain: Optional[PathLike] = None,
        grain_scale: Optional[float] = None,
        grain_depth: Optional[float] = None,
        vary: Optional[dict] = None,
        point_sizes: Optional[Iterable[float]] = None,
        point_opacities: Optional[Iterable[float]] = None,
        corners: Optional[Iterable[int]] = None,
        filled: Optional[bool] = None,
        ribbon: Union[str, dict, None] = None,
        backface: Optional[float] = None,
        occlusion: Optional[bool] = None,
        align: Optional[str] = None,
        mirror: Optional[str] = None,
        radial: Optional[int] = None,
        radial_axis: Optional[str] = None,
        symmetry_center: Optional[Sequence[float]] = None,
        stencil: Optional[PathLike] = None,
        stencil_center: Optional[Sequence[float]] = None,
        stencil_size: Optional[float] = None,
        stencil_rotation: Optional[float] = None,
        stencil_tile: Optional[bool] = None,
        stencil_invert: Optional[bool] = None,
        values: Optional[Mapping[str, Union[float, str]]] = None,
    ) -> dict:
        """Paints one stroke (one undo step) on a paint layer, through the points given as

        - ``rays``: ``(ox, oy, oz, dx, dy, dz)`` each, painted where the ray from ``o`` along
          ``d`` meets the model, as the pointer paints in the 3D view; or
        - ``uvs``: ``(u, v)`` each, in the Texture Set's UV space (``v`` up from the bottom; a
          UDIM tile's own square for UDIM sets).

        A point that misses the model (or lies on another Texture Set) lifts the brush. The
        brush is ``size`` (its radius as a share of the model's size, 0.03 if neither is given)
        or ``radius`` (in the model's units) wide, with ``hardness``, ``flow``, ``opacity`` and
        ``spacing`` as in the application. ``tool`` is ``"paint"`` (the default),
        ``"erase"``, ``"smudge"``, ``"clone"`` or ``"blur"``. Paint deposits the channels
        given: ``base_color`` and ``emissive`` (``"#rrggbb"``), ``roughness``, ``metallic``,
        ``height`` (-1 to 1), ``channel_opacity``, and ``values`` for any channel by its name.

        With ``fill`` (``"triangle"``, ``"polygon"``, ``"mesh"``, ``"uv_island"`` or
        ``"material"``) the stroke fills what each point selects with the values given, whole
        (or, with the erase tool, clears it), as the Polygon Fill tool does; the result then
        also says how many ``triangles`` were covered.

        With ``path`` the points are the points of a path, as the Path tool lays them: the
        stroke runs along the smooth curve through them on the surface (back to the first
        point with ``closed``), and the path stays with the stroke, so its points can be moved
        in the application afterward. ``point_sizes`` and ``point_opacities`` give a number for
        each point: the brush's size there as a share of the stroke's (0.01 to 10), and how far
        its opacity is reached. ``corners`` lists the points (by number, from 0) the path turns
        sharply at. A path paints, erases, smudges or blurs, by its ``tool``. The result then also
        names the ``path`` (the index of its stroke on the layer).

        A path that is ``filled`` covers what it goes round instead of its line. With ``ribbon`` a
        picture is laid along it, as wide as the brush: the name of a built-in ribbon
        (``"stitches"``, ``"zip"``, ``"rope"``, ``"chain"``, ``"weld"``, ...), of an image or a
        file; or a dict with ``picture`` or ``text`` (what it says, or a dict as :meth:`set_text`
        takes it) and any of ``fit`` (``"repeat"``, ``"stretch"``, ``"once"``), ``stretch`` (the
        length of a repeat), ``start`` and ``end`` (the shares of the picture only the path's ends
        show), ``align`` (where along the path it lies once, 0 to 1), ``offset`` (slid along, in
        repeats), ``flip`` (``[along, across]``), ``colors`` (its own) and ``relief`` (its
        brightness shapes the height).

        With ``particles`` the stroke is a particle brush's: at each point particles leave the
        brush (``radius`` or ``size`` is the area they leave from) and travel over the surface,
        painting as they go, thinner and fainter toward the end of their life. Give a
        preset's name (``"leaks"``, ``"rain"``, ``"spread"``, ``"veins"``, ``"wind"``) or a
        dict: ``preset`` to start from, and any of ``count`` (particles at a time, 1 to 32),
        ``life`` (how far they travel, in brush radii), ``size`` (a particle's, as a share of
        the brush's), ``pull`` and ``direction`` (how strongly they are drawn one way, and
        which: ``[0, -1, 0]`` is down), ``spread`` (how much each goes its own way),
        ``wander`` (how much they meander), ``taper`` and ``fade`` (the share of its size and
        flow a particle has left at its end), ``seed`` (the same seed paints the same
        stroke). The result then also says how many ``particles`` and ``samples`` the stroke
        has.

        Smudge, clone and blur move the paint that is there, in ``channels`` (names such as
        ``"base_color"``; every channel of the Texture Set when not given), reading the layers
        below as well with ``sample_all``. A clone stroke copies from ``source``: where its
        first point copies from (a ray for a stroke by rays, a UV for one by UVs); the points
        after it copy from as far away. ``blur`` is the blur's kernel as a share of the brush
        (0.02 to 2).

        ``image`` (a file, or the name of an image the project has already) paints that
        picture instead of a flat value, on ``image_channel`` (``"base_color"``). It lies in
        the view: by UVs its center is the UV ``image_center`` (the middle of the square) and
        it is ``image_size`` UV units high (1); by rays the center is in view units (0, 0 the
        middle; the view is 2 high) and the size a share of the view's height. It is turned
        ``image_rotation`` degrees and repeated with ``image_tile``; with ``image_space``
        ``"brush"`` it is laid across each dab instead. A file is imported into the project
        the first time (an undo step of its own).

        The brush's stamp and dynamics are the Brush panel's: ``alpha`` (``"round"``, a
        built-in alpha such as ``"star"``, an imported one's name, or an image file to
        import), ``angle`` in degrees, ``aspect``, ``follow_path``, ``size_jitter``,
        ``angle_jitter``, ``flow_jitter``, ``scatter``, ``size_fade_in`` and ``flow_fade_in``
        (in brush radii), ``backface`` (degrees from the view direction beyond which surfaces
        are not painted), ``occlusion`` (no painting through the model) and ``align``
        (``"camera"``, ``"surface"``, ``"uv"`` or ``"stroke"``). ``size_fade_out`` and
        ``opacity_fade_out`` taper the stroke's end. ``more_alphas`` are up to three further
        shapes: every dab takes one of them all at random. ``grain`` is a texture (a built-in one
        such as ``"paper"`` or ``"canvas"``, an imported alpha or a file; ``"none"``) that lies
        still on the surface under the stroke, one repeat ``grain_scale`` brush radii wide,
        keeping paint off its dark parts by ``grain_depth``. ``vary`` makes dabs differ in what
        they deposit: a dict of ``hue``, ``saturation``, ``lightness``, ``roughness`` and
        ``height``, each 0 to 1.

        Or take a brush of the shelf by name with ``brush`` (``"Dry brush"``; see
        :meth:`brushes`): its size, stamp, grain and dynamics, changed by whatever else is given.

        Symmetry, for strokes by rays: ``mirror`` names the axes to mirror across (``"x"``,
        ``"xz"``), ``radial`` is the number of copies turned about ``radial_axis`` (``"y"``),
        both about ``symmetry_center`` (the model's center).

        ``stencil`` (an image, named as ``image`` is) masks every dab: paint passes where it
        is white. It is placed like an image, by ``stencil_center``, ``stencil_size``,
        ``stencil_rotation`` and ``stencil_tile``; ``stencil_invert`` passes where it is black.

        Smudge, clone, blur, images, stencils and occlusion work on what is seen: strokes by
        rays are seen through ``camera``: a dict with ``eye`` and ``target`` (and ``up``,
        ``fov`` in degrees, ``aspect``), or, when not given, a view from the first ray's start
        along it.

        With ``mask`` (``True``: the mask's last Paint effect; or an effect's id or name), the
        stroke paints the layer's mask instead, with the gray ``value`` (1, white, shows the
        layer). Returns the number of points and how many were on the surface."""
        return self.call(
            "paint",
            layer=layer,
            rays=[list(r) for r in rays] if rays is not None else None,
            uvs=[list(p) for p in uvs] if uvs is not None else None,
            set=set,
            mask=mask,
            tool=tool,
            size=size,
            radius=radius,
            hardness=hardness,
            flow=flow,
            opacity=opacity,
            spacing=spacing,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            height=height,
            emissive=emissive,
            value=value,
            channel_opacity=channel_opacity,
            values=dict(values) if values is not None else None,
            fill=fill,
            path=path,
            closed=closed,
            particles=particles,
            channels=list(channels) if channels is not None else None,
            source=list(source) if source is not None else None,
            blur=blur,
            sample_all=sample_all,
            camera=camera,
            image=str(image) if image is not None else None,
            image_channel=image_channel,
            image_center=list(image_center) if image_center is not None else None,
            image_size=image_size,
            image_rotation=image_rotation,
            image_tile=image_tile,
            image_space=image_space,
            alpha=str(alpha) if alpha is not None else None,
            angle=angle,
            aspect=aspect,
            follow_path=follow_path,
            size_jitter=size_jitter,
            angle_jitter=angle_jitter,
            flow_jitter=flow_jitter,
            scatter=scatter,
            size_fade_in=size_fade_in,
            flow_fade_in=flow_fade_in,
            size_fade_out=size_fade_out,
            opacity_fade_out=opacity_fade_out,
            brush=brush,
            more_alphas=[str(a) for a in more_alphas] if more_alphas is not None else None,
            grain=str(grain) if grain is not None else None,
            grain_scale=grain_scale,
            grain_depth=grain_depth,
            vary=vary,
            point_sizes=list(point_sizes) if point_sizes is not None else None,
            point_opacities=list(point_opacities) if point_opacities is not None else None,
            corners=list(corners) if corners is not None else None,
            filled=filled,
            ribbon=_picture(ribbon, "picture"),
            backface=backface,
            occlusion=occlusion,
            align=align,
            mirror=mirror,
            radial=radial,
            radial_axis=radial_axis,
            symmetry_center=list(symmetry_center) if symmetry_center is not None else None,
            stencil=str(stencil) if stencil is not None else None,
            stencil_center=list(stencil_center) if stencil_center is not None else None,
            stencil_size=stencil_size,
            stencil_rotation=stencil_rotation,
            stencil_tile=stencil_tile,
            stencil_invert=stencil_invert,
        )

    def mask(self, layer: LayerRef, set: SetRef = None) -> Optional[dict]:
        """The layer's mask, or ``None``: ``enabled``, ``invert``, ``base`` and its
        ``effects`` from the bottom up, each with its ``id``, ``name``, ``enabled``,
        ``opacity``, ``blend`` and ``kind`` (the kind's settings; a Paint effect's strokes
        are counted)."""
        return self.call("mask", layer=layer, set=set)

    def add_mask(self, layer: LayerRef, base: str = "white", set: SetRef = None) -> None:
        """Gives a layer a mask: ``"white"`` shows it everywhere, ``"black"`` nowhere."""
        self.call("add_mask", layer=layer, base=base, set=set)

    def set_mask(
        self,
        layer: LayerRef,
        enabled: Optional[bool] = None,
        invert: Optional[bool] = None,
        base: Optional[str] = None,
        set: SetRef = None,
    ) -> None:
        self.call("set_mask", layer=layer, enabled=enabled, invert=invert, base=base, set=set)

    def remove_mask(self, layer: LayerRef, set: SetRef = None) -> None:
        self.call("remove_mask", layer=layer, set=set)

    def add_effect(self, layer: LayerRef, kind: str, set: SetRef = None, **settings: Any) -> int:
        """Adds an effect on top of a layer's mask (a black mask is made if it has none) and
        returns its id. ``kind`` is ``paint``, ``fill``, ``picture`` (with ``texture`` and
        ``placement``, as :meth:`set_fill` has them), ``graph`` (with ``graph``, ``values``,
        ``seed`` and ``placement``: see :meth:`graphs`), ``levels``, ``curve``, ``blur``,
        ``warp`` or a generator: ``edge_wear``, ``dirt``, ``directional``, ``gradient``,
        ``noise``, ``cellular``, ``scratches``, ``mesh_map``, ``color_selection``.

        ``settings`` are ``name``, ``opacity``, ``blend`` (e.g. ``"Multiply"``), ``enabled``
        and any setting of the kind by name, as :meth:`mask` shows them: ``value`` for fill;
        ``low``, ``high``, ``gamma`` for levels; ``radius`` for blur; ``level``, ``contrast``
        and ``breakup`` (``{"amount": ..., "scale": ..., "seed": ...}``) for edge wear; and so
        on. Values outside what the application's sliders allow are refused."""
        return self.call("add_effect", layer=layer, kind=kind, set=set, **settings)

    def set_effect(
        self, layer: LayerRef, effect: LayerRef, set: SetRef = None, **settings: Any
    ) -> None:
        """Changes a mask effect (by id or name): the same settings as :meth:`add_effect`."""
        self.call("set_effect", layer=layer, effect=effect, set=set, **settings)

    def remove_effect(self, layer: LayerRef, effect: LayerRef, set: SetRef = None) -> None:
        self.call("remove_effect", layer=layer, effect=effect, set=set)

    def delete_layer(self, layer: LayerRef, set: SetRef = None) -> None:
        self.call("delete_layer", layer=layer, set=set)

    def quick_mask(self, action: str = "edit", set: SetRef = None) -> bool:
        """The quick mask of a Texture Set: a mask painted for the moment that limits the
        strokes painted after it. ``"edit"`` adds it when there is none: a layer named
        ``"Quick mask"`` at the top of the stack, whose mask is painted like any other
        (``paint("Quick mask", mask=True, value=1.0, ...)``; white lets strokes through).
        Strokes painted on other layers afterward paint only where it lets them, and keep
        that whatever becomes of the quick mask. ``"invert"`` turns it inside out and
        ``"clear"`` removes it. It is never exported. Returns whether the quick mask now
        limits strokes (an empty one does not)."""
        return self.call("quick_mask", action=action, set=set)

    def skew_map(self, action: str = "edit", set: SetRef = None) -> bool:
        """The skew map of a Texture Set, for baking: rays that project a high poly leave the
        paint mesh along its smoothed normals, which lean near its edges, and the detail
        projected there leans with them. Where the skew map is painted, rays leave straight.
        ``"edit"`` adds it when there is none: a layer named ``"Bake skew"`` at the top of the
        stack, whose mask is painted like any other (``paint("Bake skew", mask=True,
        value=1.0, ...)``); ``"clear"`` removes it. It is never exported. Bake again
        (:meth:`bake`) for it to take effect. Returns whether the next bake uses a skew map
        (one with paint on it, on a Texture Set with a high poly)."""
        return self.call("skew_map", action=action, set=set)

    # ----- Plugins ----------------------------------------------------------------------------

    def load_plugin(self, path: PathLike, allow: Iterable[str] = ()) -> dict:
        """Starts the plugin in folder ``path``, allowed to do what ``allow`` says (``"edit"``,
        ``"projects"``, ``"files"``, ``"all-files"``): everything its ``plugin.json`` asks for has
        to be among it. Returns what it adds. Nothing runs that was not loaded, and what plugins
        ask the user stays unanswered."""
        return self.call("load_plugin", path=str(path), allow=list(allow))

    def unload_plugin(self, plugin: str) -> None:
        """Stops a plugin (its id, or its name)."""
        self.call("unload_plugin", plugin=plugin)

    def plugins(self) -> list:
        """The plugins that were loaded, with what each adds and the last lines of its log."""
        return self.call("plugins")

    def run_plugin_action(self, plugin: str, action: str) -> Any:
        """Chooses an entry of a plugin's menu and waits for it; what its function gave."""
        return self.call("run_plugin_action", plugin=plugin, action=action)

    def plugin_rows(
        self, plugin: str, panel: Optional[str] = None, tool: Optional[str] = None
    ) -> list:
        """The rows a plugin shows in a panel, or for a tool."""
        return self.call("plugin_rows", plugin=plugin, panel=panel, tool=tool)

    def set_plugin_row(
        self,
        plugin: str,
        row: str,
        value: Any = None,
        panel: Optional[str] = None,
        tool: Optional[str] = None,
    ) -> None:
        """Changes a row of a plugin's panel or tool, by its label, as the user would; or presses
        a button."""
        self.call("set_plugin_row", plugin=plugin, row=row, value=value, panel=panel, tool=tool)

    def use_plugin_tool(self, plugin: str, tool: str, rays: Iterable[Iterable[float]]) -> None:
        """Presses a plugin's tool at the first ray, drags it over the others and lets go."""
        self.call("use_plugin_tool", plugin=plugin, tool=tool, rays=[list(r) for r in rays])

    def import_with_plugin(self, plugin: str, importer: str, path: PathLike) -> Any:
        """Has a plugin's importer read a file."""
        return self.call("import_with_plugin", plugin=plugin, importer=importer, path=str(path))

    def undo(self) -> None:
        self.call("undo")

    def redo(self) -> None:
        self.call("redo")

    def replace_mesh(self, path: PathLike) -> dict:
        """Replaces the project's mesh with the file ``path``: a revised version of the model.
        Texture Sets stay with their materials (by name), with their layers, masks and
        settings; strokes are applied again where they lie in space; a material that is new
        gets a Texture Set; baked mesh maps are dropped (bake again). The undo history starts
        anew. Returns the project as :meth:`info` does."""
        return self.call("replace_mesh", path=str(path))

    def files(self) -> list:
        """The files the project is made of, a dict for each: ``name``, ``is`` (``"mesh"``,
        ``"bake"``: a high poly or a cage, or ``"image"``), ``path``, ``state`` (``"same"``,
        ``"changed"`` since the project read it, or ``"missing"``) and ``copy`` (the project
        carries one, and does not need the file)."""
        return self.call("files")

    def update_files(self, names: Optional[Iterable[str]] = None) -> list:
        """Reads the images that changed on disk again (default: all of them) and puts them
        wherever they are used, as one undo step. (A changed mesh: :meth:`replace_mesh`.)
        Returns :meth:`files`."""
        return self.call("update_files", names=list(names) if names is not None else None)

    def set_color_space(self, image: str, space: str) -> list:
        """Says what the colors of an imported image (by its name) are: ``"srgb"``,
        ``"linear_srgb"``, ``"aces_cg"``, ``"aces2065_1"``, ``"display_p3"`` or
        ``"linear_rec2020"``. It is read again, and changes wherever it is used. Returns
        :meth:`files`."""
        return self.call("set_color_space", image=image, space=space)

    def find_files(self, folder: PathLike) -> list:
        """Looks for the files that are missing in ``folder`` and below, by their names.
        Returns :meth:`files`."""
        return self.call("find_files", folder=str(folder))

    def set_file(self, file: str, path: PathLike) -> list:
        """Says where a file of the project (its name or path) is now. Returns :meth:`files`."""
        return self.call("set_file", file=str(file), path=str(path))

    def embed_mesh(self, embed: bool = True) -> list:
        """Whether the project file has a copy of the mesh (the default) or needs the mesh's own
        file to open: where it is, or beside the project. Returns :meth:`files`."""
        return self.call("embed_mesh", embed=embed)

    def export_model(
        self,
        path: PathLike,
        textures: Optional[bool] = None,
        polygons: Optional[bool] = None,
        subdivide: Optional[int] = None,
        relief: Optional[float] = None,
        size: Optional[int] = None,
        padding: Optional[int] = None,
        sets: Optional[Iterable[Union[int, str]]] = None,
        bake: Optional[bool] = None,
    ) -> dict:
        """Writes the model as a file for other programs, with its UVs and its textures on it:
        ``.glb`` or ``.usdz`` (one file), or ``.gltf``, ``.obj`` or ``.usda`` with the textures
        in a folder beside it.

        ``textures=False`` leaves them out. ``polygons`` keeps faces with more than three corners
        (OBJ and USD), ``subdivide`` cuts every triangle into four that many times, and
        ``relief`` makes the painted height the model's shape, that many meters from the lowest
        to the highest. ``size``, ``bake``, ``padding`` and ``sets`` are those of :meth:`export`.
        Returns ``model`` (the files) and ``textures``."""
        return self.call(
            "export_model",
            path=str(path),
            textures=textures,
            polygons=polygons,
            subdivide=subdivide,
            relief=relief,
            size=size,
            bake=bake,
            padding=padding,
            sets=list(sets) if sets is not None else None,
        )

    def export_presets(self) -> list:
        """Names of the export presets (built-in and the user's)."""
        return self.call("export_presets")

    def export(
        self,
        folder: PathLike,
        preset: Optional[str] = None,
        format: Optional[str] = None,
        size: Optional[int] = None,
        padding: Optional[int] = None,
        sets: Optional[Iterable[Union[int, str]]] = None,
        quality: Optional[int] = None,
        bake: Optional[bool] = None,
        color_space: Optional[str] = None,
        layered: Optional[bool] = None,
        plugins: Optional[Iterable[str]] = None,
    ) -> dict:
        """Exports textures with a preset (``format``: ``png``, ``tga``, ``tiff``, ``jpeg`` with a
        ``quality`` from 1 to 100, or ``exr`` with colors as linear light; ``size``:
        output edge, 0 for each Texture Set's own). Texture Sets worked on smaller than ``size``
        are painted again at it, a UDIM tile at a time, and their mesh maps baked at it (or, with
        ``bake=False``, enlarged). Colors are written in ``color_space``: ``"srgb"`` as usual, or
        ``"linear_srgb"``, ``"aces_cg"``, ``"aces2065_1"``, ``"display_p3"``,
        ``"linear_rec2020"``. With ``layered=True`` tiled materials (:meth:`tile_layer`) are
        apart: textures without them, how much of each texel is each one's, and one repeat of
        each; the manifest says how they go together. ``plugins``: what plugins write with the
        textures (``"plugin/exporter"``, see :meth:`load_plugin`). What is given here is for this
        export only: a later one without it uses the usual again. Returns the manifest path and
        the files."""
        return self.call(
            "export",
            folder=str(folder),
            preset=preset,
            format=format,
            size=size,
            padding=padding,
            quality=quality,
            bake=bake,
            color_space=color_space,
            layered=layered,
            plugins=list(plugins) if plugins is not None else None,
            sets=list(sets) if sets is not None else None,
        )
