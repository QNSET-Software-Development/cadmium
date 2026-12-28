"""Run by Blender in the background: writes an Alembic file of one face that goes in.

    blender --background --factory-startup --python make_concave.py -- <folder>
"""
import bpy, os, sys

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
# An L lying flat (Blender's Z is up), its corner that goes in at (1, 1). Listed so that a fan from
# the first corner would cover what is outside of it.
corners = [(2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (0, 0)]
me = bpy.data.meshes.new("Ell")
me.from_pydata([(x, y, 0.0) for x, y in corners], [], [tuple(range(6))])
uv = me.uv_layers.new(name="UVMap")
for loop in me.loops:
    x, y = corners[loop.vertex_index]
    uv.data[loop.index].uv = (x / 2, y / 2)
me.update()
bpy.context.scene.collection.objects.link(bpy.data.objects.new("Ell", me))
bpy.context.view_layer.update()
bpy.ops.wm.alembic_export(filepath=os.path.join(out, "concave.abc"), start=1, end=1,
                          uvs=True, normals=True, face_sets=False)
print("ABC FILE WRITTEN")
