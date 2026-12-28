"""Run by Blender in the background: writes Alembic test files and what is in them.

    blender --background --factory-startup --python make_abc.py -- <folder>
"""
import bpy, sys, json, os
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out, exist_ok=True)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def describe(path):
    """Triangles, materials and bounds (Y up, as Alembic has them) of the scene's meshes."""
    deps = bpy.context.evaluated_depsgraph_get()
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    objects = []
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        me = o.evaluated_get(deps).to_mesh()
        me.calc_loop_triangles()
        for v in me.vertices:
            w = o.matrix_world @ v.co
            y_up = Vector((w.x, w.z, -w.y))
            lo = Vector(map(min, lo, y_up))
            hi = Vector(map(max, hi, y_up))
        uv = me.uv_layers.active
        objects.append({
            "name": o.name,
            "triangles": len(me.loop_triangles),
            "polygons": len(me.polygons),
            "materials": [m.name for m in o.data.materials if m],
            "uvs": bool(uv),
        })
    json.dump({"objects": objects, "min": list(lo), "max": list(hi)}, open(path, "w"), indent=1)


# 1. A box with two materials and UVs, a ball parented to a scaled, turned empty.
reset()
bpy.ops.mesh.primitive_cube_add(size=2, location=(1, 2, 3))
box = bpy.context.object
box.name = "Box"
body, trim = bpy.data.materials.new("Body"), bpy.data.materials.new("Trim")
box.data.materials.append(body)
box.data.materials.append(trim)
for i, p in enumerate(box.data.polygons):
    p.material_index = 0 if i < 4 else 1
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.5, location=(-2, 0, 0))
ball = bpy.context.object
ball.name = "Ball"
ball.data.materials.append(body)
bpy.ops.object.empty_add(location=(0, 0, 1))
rig = bpy.context.object
rig.name = "Rig"
rig.scale = (2, 2, 2)
rig.rotation_euler = (0.0, 0.0, 0.5)
ball.parent = rig
bpy.context.view_layer.update()
bpy.ops.wm.alembic_export(filepath=os.path.join(out, "scene.abc"), start=1, end=1,
                          uvs=True, normals=True, face_sets=True, flatten=False)
describe(os.path.join(out, "scene.json"))

# 2. One plane without UVs or materials.
reset()
bpy.ops.mesh.primitive_plane_add(size=2)
plane = bpy.context.object
plane.name = "Bare"
while plane.data.uv_layers:
    plane.data.uv_layers.remove(plane.data.uv_layers[0])
bpy.context.view_layer.update()
bpy.ops.wm.alembic_export(filepath=os.path.join(out, "bare.abc"), start=1, end=1,
                          uvs=False, normals=False, face_sets=False)
describe(os.path.join(out, "bare.json"))

# 3. An animated cube (three frames): the first frame is what is imported.
reset()
bpy.ops.mesh.primitive_cube_add(size=1)
cube = bpy.context.object
cube.name = "Mover"
cube.location = (0, 0, 0)
cube.keyframe_insert("location", frame=1)
cube.location = (5, 0, 0)
cube.keyframe_insert("location", frame=3)
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
bpy.ops.wm.alembic_export(filepath=os.path.join(out, "moving.abc"), start=1, end=3, uvs=True)
bpy.context.scene.frame_set(1)
describe(os.path.join(out, "moving.json"))
print("ABC FILES WRITTEN")
