"""
Trellis UI - photos or a text in, a textured model in the viewport.

TRELLIS needs Python 3.11 and CUDA modules that cannot run inside Blender. It lives in its own folder and works in its
own process (worker.py). This file is the user interface:

    engine.py   what the engine folder must contain, downloads, hardware check, best settings
    worker.py   the generation itself
    pump()      the only link between threads and Blender: it empties state.events in the main thread

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import json
import math
import queue
import random
import re
import subprocess
import textwrap
import threading
import time
import traceback
from pathlib import Path

import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)

from . import engine

MARK = "@trellis@"                      # the same in worker.py
MAX_LINES = 1000
MAX_PHOTOS = 8
SHARP = 60                              # edges above this angle stay sharp, the same in worker.py
POOR_MATCH = 0.68                       # outlines of a photo and the model that overlap less do not belong together
DINO_LICENSE = "https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/blob/main/LICENSE.md"
PHOTO_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}      # what the engine reads by itself


# --------------------------------------------------------------------------- state


class State:
    def __init__(self):
        self.events = queue.Queue()     # (function, arguments) from any thread, called by pump()
        self.checked = False            # whether this PC was looked at, set by start_check()
        self.check_wanted = False       # the panel is on screen for the first time
        self.hardware = None            # engine.Hardware
        self.files = None               # [engine.Status]
        self.busy = ""                  # "check", "setup" or "generate"
        self.progress, self.text, self.started = 0.0, "", 0.0
        self.error, self.result, self.hint = "", "", ""
        self.setup = None               # engine.Setup while it runs
        self.worker = None              # Worker, stays alive between runs if there is enough RAM
        self.job = {}                   # what the worker was told to do
        self.lines = []                 # [(text, is_error)] of the log
        self.shown = 0                  # how many of them the list in the panel already has
        self.last_row = 0               # the row that sync_log() has selected
        self.columns = self.wrapped = 32        # characters per row: now, and when the rows were made
        self.unwritten = []             # lines that wait for the engine folder to exist

state = State()
thumbnails = None                       # small pictures of the additional photos, path -> preview


def post(function, *arguments):
    state.events.put((function, arguments))


def preferences():
    return bpy.context.preferences.addons[__package__].preferences


def engine_root():
    return Path(bpy.path.abspath(preferences().folder))


def log_file():
    return engine_root() / "logs" / "trellis.log"


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


# --------------------------------------------------------------------------- log


def add_line(text, error=False):
    """Main thread only. Other threads use post(add_line, ...)."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for line in str(text).splitlines():
        if not line.strip():
            continue
        state.lines.append((line.rstrip(), error))
        state.unwritten.append(f"{stamp}  {'ERROR  ' if error else ''}{line.rstrip()}\n")
    if len(state.lines) > MAX_LINES * 1.2:
        del state.lines[:-MAX_LINES]
        state.shown = -1                # make all rows again
    write_log()


def write_log():
    """The log file appears together with the engine folder, a mere look at the panel leaves no traces on the disk."""
    if state.unwritten and engine_root().is_dir():
        try:
            path = log_file()
            path.parent.mkdir(exist_ok=True)
            if path.is_file() and path.stat().st_size > 2_000_000:
                path.replace(path.with_name("trellis.old.log"))
            with open(path, "a", encoding="utf-8") as stream:
                stream.writelines(state.unwritten)
            state.unwritten.clear()
        except OSError as error:
            state.unwritten.clear()
            print("Trellis UI: cannot write the log:", error)


def sync_log():
    """
    Bring the list in the panel in step with state.lines. Long lines take several rows, so all rows are made again when
    the sidebar gets another width. The list follows new lines until the user selects another row.
    """
    manager = bpy.context.window_manager
    rows = manager.trellis_ui_log
    follow = manager.trellis_ui_log_index in (state.last_row, len(rows) - 1)
    if state.wrapped != state.columns or not 0 < state.shown <= len(state.lines) or not rows:
        rows.clear()
        state.shown, state.wrapped, follow = 0, state.columns, True
    for text, error in state.lines[state.shown:]:
        for part in textwrap.wrap(text, state.wrapped, subsequent_indent="   "):
            row = rows.add()
            row.text, row.error = part, error
    state.shown = len(state.lines)
    if follow:
        manager.trellis_ui_log_index = state.last_row = max(len(rows) - 1, 0)


# --------------------------------------------------------------------------- main loop


def pump():
    """Timer. Applies in the main thread what the background threads have reported."""
    changed = bool(state.busy)
    while True:
        try:
            function, arguments = state.events.get_nowait()
        except queue.Empty:
            break
        changed = True
        try:
            function(*arguments)
        except Exception:
            traceback.print_exc()
            finish(f"{function.__name__}: {traceback.format_exc().splitlines()[-1]}")
    if state.check_wanted and not state.busy:
        state.check_wanted = False
        start_check()
    emptied = state.lines and not bpy.context.window_manager.trellis_ui_log        # another .blend was opened
    if changed or emptied or state.wrapped != state.columns:
        sync_log()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return 0.25


def begin(kind, text):
    state.busy, state.text, state.progress, state.started = kind, text, 0.0, time.time()
    state.error = state.result = state.hint = ""


def set_progress(value, text):
    state.progress, state.text = value, text


def finish(error="", result=""):
    state.busy, state.setup = "", None
    state.error, state.result = error, result
    if error:
        add_line(error, error=True)


def in_background(kind, text, work, done):
    """Run work() in a thread, then done(its result) in the main thread. The result is None after a failure."""
    begin(kind, text)

    def body():
        result, error, note = None, "", ""
        try:
            result = work()
        except engine.Stopped:
            note = "Stopped, Download continues from here"
        except Exception as problem:
            error = str(problem) or type(problem).__name__
            if not isinstance(problem, engine.SetupError):
                post(add_line, traceback.format_exc())
        post(finish, error, note)
        post(done, result)

    threading.Thread(target=body, daemon=True).start()


# --------------------------------------------------------------------------- check and set-up


def start_check():
    root, state.checked = engine_root(), True

    def show(result):
        if result is None:
            return
        state.hardware, state.files = result
        hw = state.hardware
        if hw.gpu:
            add_line(f"{hw.gpu}: {hw.vram:.1f} GB of video memory, {hw.vram_free:.1f} GB free, driver {hw.driver}")
        add_line(f"{hw.cpu}, {hw.ram:.0f} GB of RAM, {hw.disk_free:.0f} GB free on disk")
        for problem in hw.problems:
            add_line(problem, error=True)
        here = ", ".join(status.part.title for status in state.files if status.ok)
        add_line(f"{root}: installed are {here or 'no parts'}")

    in_background("check", "Checking this PC", lambda: (engine.detect_hardware(root), engine.check_files(root)), show)


def start_setup(keys=None):
    """Install the parts with these keys, or only test what is there."""
    root = engine_root()
    stop_worker()                                      # Windows cannot replace files that are in use
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return finish(f"Cannot create the engine folder: {error}")
    setup = engine.Setup(root, lambda text: post(add_line, text), lambda value, text: post(set_progress, value, text),
                         state.hardware.index if state.hardware else 0)

    def work():
        setup.run(keys) if keys else setup.test()
        return "Installed, ready to generate" if keys else "The engine works"

    def show(result):
        state.files = engine.check_files(root)
        if result:
            state.result = result

    in_background("setup", "Starting" if keys else "Testing the engine", work, show)
    state.setup = setup


# --------------------------------------------------------------------------- generation


class Worker:
    """The engine process. Closing its stdin ends it, so it can never outlive Blender."""

    def __init__(self, root, gpu_index):
        self.process = subprocess.Popen(
            engine.engine_command(root, Path(__file__).with_name("worker.py"), "--home", root), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=root,
            env=engine.child_environment(gpu_index), **engine.NO_WINDOW)
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in self.process.stdout:
            text, mark, message = line.partition(MARK)
            if text.strip():
                post(add_line, text.rstrip())
            if mark:
                post(on_message, self, json.loads(message))
        post(on_exit, self, self.process.wait())

    def send(self, job):
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()


def stop_worker():
    worker, state.worker = state.worker, None
    if worker:
        worker.process.kill()


def on_message(worker, message):
    if worker is not state.worker or state.busy != "generate":
        return                                         # a run that was cancelled in the meantime
    kind = message["kind"]
    if kind == "progress":
        set_progress(message.get("value", state.progress), message["text"])
        return
    if not worker.keep:
        stop_worker()                                  # frees the memory before Blender needs it
    if kind == "error":
        finish(message["text"])
    elif kind == "done":
        add_model(state.job["output"], state.job["name"], state.job["size"])
        for ending in (".npz", "_raw.npz"):            # only the way into Blender, the GLB files stay
            Path(state.job["output"] + ending).unlink(missing_ok=True)
        finish(result=f"{message['triangles']:,} triangles in {clock(time.time() - state.started)}")
        add_line(f"{state.job['name']}: {state.result}")
        poor = [name for name, match, share in zip(state.job["names"][1:], message["matches"][1:], message["trust"][1:])
                if match < POOR_MATCH or share < 0.3]
        if poor:
            state.hint = (f"{' and '.join(poor)} {'do' if len(poor) > 1 else 'does'} not fit the main photo well. "
                          "Is the pose there the same?")
            add_line(state.hint)


def on_exit(worker, code):
    if worker is state.worker:
        state.worker = None
        if state.busy == "generate":
            finish(f"The engine stopped unexpectedly (code {code & 0xFFFFFFFF:#x}). Press Test Engine in Setup")


def text_of(props):
    """The text that steers the run: the prompt, or the hint that goes with the photos."""
    return (props.prompt if props.source == 'TEXT' else props.hint).strip()


def is_second(props):
    """TRELLIS.2 knows only photos, a text always goes to TRELLIS."""
    return props.model == 'SECOND' and props.source == 'PHOTOS'


def missing(props):
    """The parts of the engine that a run with the current settings needs and that are not there yet."""
    resolution = settings_of(props)["resolution"]
    keys = engine.needed(resolution, bool(text_of(props)) or props.source == 'TEXT')
    return [status for status in state.files or () if not status.ok and status.part.key in keys]


def settings_of(props):
    """What a run will use: the values for this PC, or the ones set by hand."""
    second = is_second(props)
    if props.auto:
        settings = dict(engine.best_settings(state.hardware, second), mix='AVERAGE')
    else:
        settings = dict(mix=props.mix, half=props.precision == 'HALF', steps=props.steps_2 if second else props.steps,
                        resolution=int(props.resolution) if second else 0, texture=int(props.texture),
                        triangles=props.triangles, structure_guidance=props.structure_guidance,
                        detail_guidance=props.detail_guidance, keep_loaded=props.keep_loaded)
    by_text = props.source == 'TEXT'                   # then there is no photo to choose a rough shape by
    strength = props.prompt_strength if by_text else props.hint_strength
    return dict(settings, prompt=text_of(props), text_guidance=strength, tries=1 if by_text else props.tries,
                seed=props.seed, size=props.size, raw=props.raw, facets=props.facets, fur=props.fur)


def describe(settings, photos):
    model = f"resolution {settings['resolution']}" if settings["resolution"] else \
        f"{'half' if settings['half'] else 'full'} precision"
    lines = [f"{model}, {settings['steps']} steps", f"{settings['texture']} px texture",
             f"{settings['triangles']:,} triangles"]
    if photos > 1:
        lines.insert(0, f"{photos} photos, {'all at once' if settings['mix'] == 'AVERAGE' else 'in turns'}")
    return lines


def image_path(image):
    return Path(bpy.path.abspath(image.filepath, library=image.library))


def image_for_engine(image, folder):
    """The path of the image file, or a copy of the pixels when the image exists only inside Blender."""
    path = image_path(image)
    if (image.source == 'FILE' and not image.packed_file and not image.is_dirty and path.is_file()
            and path.suffix.lower() in PHOTO_TYPES):
        return str(path)
    width, height = image.size
    if not width or not image.channels:
        raise ValueError(f"Blender cannot read the image {image.name}")
    pixels = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, image.channels)[::-1].clip(0, 1)
    if image.channels == 1:
        pixels = pixels.repeat(3, axis=2)
    if image.is_float:                                 # scene-linear, the engine expects sRGB
        colour = pixels[..., :3]
        pixels[..., :3] = np.where(colour <= 0.0031308, colour * 12.92, 1.055 * colour ** (1 / 2.4) - 0.055)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "blender_image.npy", (pixels * 255 + 0.5).astype(np.uint8))
    return str(folder / "blender_image.npy")


def photos_for_engine(props, folder):
    """The main image first, then the additional photos. None at all if a text is to make the model."""
    if props.source == 'TEXT':
        return []
    for photo in props.photos:
        if not Path(photo.path).is_file():
            raise FileNotFoundError(f"Photo not found: {photo.path}")
    return [image_for_engine(props.image, folder), *(photo.path for photo in props.photos)]


def make_mesh(name, vertices, faces):
    """from_pydata() needs 10 seconds for a raw model with 5 million triangles, this way takes 3."""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    return mesh


def new_material(name):
    """A material, its nodes, its links and its shader."""
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    nodes = material.node_tree.nodes
    shader = next(node for node in nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Roughness"].default_value = 1.0
    return material, nodes, material.node_tree.links, shader


def textured_materials(name, output, glass):
    """
    Colour from TRELLIS, or colour, roughness and metal from TRELLIS.2. If there is glass, it gets a second material
    with the same pictures and with opacity, so that game engines draw only the glass as transparent.
    """
    pictures, materials = {}, []
    for ending in ("", "_material"):
        if Path(f"{output}{ending}.png").is_file():
            pictures[ending] = bpy.data.images.load(f"{output}{ending}.png")
            pictures[ending].name = name + ending
            pictures[ending].pack()

    def picture(ending, down):
        node = nodes.new('ShaderNodeTexImage')
        node.image = pictures[ending]
        node.location = shader.location.x - 560, shader.location.y - down
        return node

    for title in (name, f"{name}_glass") if glass else (name,):
        material, nodes, links, shader = new_material(title)
        colour = picture("", 0)
        links.new(colour.outputs["Color"], shader.inputs["Base Color"])
        if title != name:
            links.new(colour.outputs["Alpha"], shader.inputs["Alpha"])
            material.surface_render_method = 'BLENDED'
        if "_material" in pictures:                    # packed as in glTF: roughness in green, metal in blue
            surface = picture("_material", 300)
            surface.image.colorspace_settings.name = 'Non-Color'
            split = nodes.new('ShaderNodeSeparateColor')
            split.location = shader.location.x - 220, shader.location.y - 300
            links.new(surface.outputs["Color"], split.inputs["Color"])
            links.new(split.outputs["Green"], shader.inputs["Roughness"])
            links.new(split.outputs["Blue"], shader.inputs["Metallic"])
        materials.append(material)
    return materials


def add_model(output, name, size):
    """
    Build the object from the engine's arrays, stand it on the 3D cursor and make it active. The raw model, if there
    is one, becomes a second object with the same place and scale. It is hidden, because both lie on top of each other.
    """
    with np.load(output + ".npz") as data:
        vertices, faces, uvs, glass = data["vertices"], data["faces"], data["uvs"], data["glass"]
    scale = size / max(np.ptp(vertices, axis=0).max(), 1e-6)
    ground = np.array([0, 0, vertices[:, 2].min()], dtype=np.float32)
    mesh = make_mesh(name, (vertices - ground) * scale, faces)
    mesh.set_sharp_from_angle(angle=math.radians(SHARP))
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uvs.ravel())
    for material in textured_materials(name, output, glass.any()):
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", glass.astype(np.int32))
    raw = None
    if Path(output + "_raw.npz").is_file():
        with np.load(output + "_raw.npz") as data:
            raw_mesh = make_mesh(f"{name}_raw", (data["vertices"] - ground) * scale, data["faces"])
            if "colours" in data:                      # TRELLIS.2 gives every vertex a colour, ready for baking
                colours = np.concatenate([data["colours"] / 255, np.ones((len(data["colours"]), 1))], 1)
                layer = raw_mesh.color_attributes.new(name="Color", type='BYTE_COLOR', domain='POINT')
                layer.data.foreach_set("color_srgb", colours.astype(np.float32).ravel())
                material, nodes, links, shader = new_material(f"{name}_raw")
                node = nodes.new('ShaderNodeVertexColor')
                node.layer_name = "Color"
                node.location = shader.location.x - 220, shader.location.y
                links.new(node.outputs["Color"], shader.inputs["Base Color"])
                raw_mesh.materials.append(material)
        raw = bpy.data.objects.new(f"{name}_raw", raw_mesh)

    manager = bpy.context.window_manager
    window = manager.windows[0] if manager.windows else None
    scene = window.scene if window else bpy.context.scene
    view_layer = window.view_layer if window else bpy.context.view_layer
    thing = bpy.data.objects.new(name, mesh)
    things = [thing, raw] if raw else [thing]
    active = view_layer.objects.active
    object_mode = active is None or active.mode == 'OBJECT'      # do not disturb editing, sculpting or painting
    for each in things:
        each.location = scene.cursor.location
        view_layer.active_layer_collection.collection.objects.link(each)
    view_layer.update()                                          # Blender 5.2 lists new objects only after this
    if raw:
        raw.hide_render = True
        if raw.name in view_layer.objects:
            raw.hide_set(True, view_layer=view_layer)
    if object_mode and thing.name in view_layer.objects:         # absent if its collection is excluded from the view
        for other in view_layer.objects.selected:
            other.select_set(False)
        thing.select_set(True)
        view_layer.objects.active = thing
    for each in manager.windows:
        for area in each.screen.areas:
            if area.type == 'VIEW_3D':
                shading = area.spaces.active.shading
                if shading.type == 'SOLID' and shading.color_type == 'MATERIAL':
                    shading.color_type = 'TEXTURE'     # otherwise the model looks plain grey
    if window and object_mode:
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message="Add TRELLIS model")
    return thing


# --------------------------------------------------------------------------- properties


def copy_auto(props, _context):
    """Switching Auto off starts from the automatic values."""
    if props.auto:
        return
    chosen = is_second(props)
    for second in (not chosen, chosen):                # the chosen model comes last, it decides what both share
        best = engine.best_settings(state.hardware, second)
        props.texture = str(best["texture"])
        for name in ("triangles", "structure_guidance", "detail_guidance", "keep_loaded"):
            setattr(props, name, best[name])
        if best["resolution"]:
            props.resolution, props.steps_2 = str(best["resolution"]), best["steps"]
        else:
            props.precision, props.steps = 'HALF' if best["half"] else 'FULL', best["steps"]


def folder_changed(_props, _context):
    stop_worker()
    state.files, state.checked = None, False


class TRELLIS_PG_line(bpy.types.PropertyGroup):
    text: StringProperty()
    error: BoolProperty()


class TRELLIS_PG_photo(bpy.types.PropertyGroup):
    path: StringProperty()


class TRELLIS_PG_settings(bpy.types.PropertyGroup):
    source: EnumProperty(
        name="Source", default='PHOTOS',
        items=(('PHOTOS', "Photos", "Make the model from one photo or several"),
               ('TEXT', "Text", "Make the model from a description. Needs the text model, less exact than photos")))
    model: EnumProperty(
        name="Model", default='FIRST',
        items=(('FIRST', "TRELLIS", "Fast, takes photos, a text or both, needs at least 6 GB of video memory"),
               ('SECOND', "TRELLIS.2", "Much finer shape, and real materials: metal, roughness, glass. Takes photos, "
                                       "with a text as a hint. Needs a separate download")))
    resolution: EnumProperty(
        name="Resolution", default='512',
        items=(('512', "512", "Raw model of one to two million triangles, 3 GB of video memory"),
               ('1024', "1024", "Raw model of five to fifteen million triangles, 5 to 7 GB of video memory"),
               ('1536', "1536", "The finest one, takes twice as long as 1024. A figure needs 6 GB of video memory, "
                                "large complex objects up to 12 GB")))
    steps_2: IntProperty(name="Steps", default=12, min=4, max=200, soft_max=50,
                         description="Sampling steps of the rough shape, the shape and the surface. TRELLIS.2 was made "
                                     "for 12, more is slower")
    prompt: StringProperty(
        name="Prompt", description="Describe one object in English: what it is, material, color, style. "
                                   "The first 60 words or so count")
    prompt_strength: FloatProperty(name="Text Fit", default=7.5, min=0, max=15,
                                   description="How closely the model follows the text")
    hint: StringProperty(
        name="Text Hint",
        description="Optional, in English: the whole object with what the photos don't show, like \"a farmer with a "
                    "large backpack on his back\". TRELLIS uses it for shape and colors, TRELLIS.2 only for the rough "
                    "shape. Needs the text model")
    hint_strength: FloatProperty(name="Hint Strength", default=12.0, min=0, max=30,
                                 description="How strongly the text pulls while the photos lead. It has its full "
                                             "strength only where no photo can see. Raise it if the hint is ignored")
    image: PointerProperty(
        name="Image", type=bpy.types.Image,
        description="One object, fully visible, seen slightly from above. The background is removed automatically, "
                    "a transparent PNG is used as it is")
    photos: CollectionProperty(type=TRELLIS_PG_photo)
    mix: EnumProperty(
        name="Photos", default='AVERAGE',
        items=(('AVERAGE', "All at Once", "Use all photos in every step. More exact, but every photo takes extra time"),
               ('TURNS', "In Turns", "Use one photo per step. As fast as a single photo")))
    auto: BoolProperty(name="Best Settings for This PC", default=True, update=copy_auto,
                       description="Choose precision, steps, texture and triangles by the video memory and RAM found")
    precision: EnumProperty(
        name="Precision", default='HALF',
        items=(('HALF', "Half", "Less memory, for cards with 6 GB. The models are practically the same"),
               ('FULL', "Full", "The original precision of TRELLIS, for cards with 8 GB and more")))
    steps: IntProperty(name="Steps", default=25, min=4, max=500, soft_max=100,
                       description="Sampling steps of the rough shape and of the details. More than 25 take longer and "
                                   "give another variant, not a better one")
    texture: EnumProperty(name="Texture", default='1024',
                          items=[(size, f"{size} px", "") for size in ('512', '1024', '2048', '4096')])
    triangles: IntProperty(name="Triangles", default=20_000, min=500, max=1_000_000, soft_max=500_000, step=1000,
                           description="Triangle count of the finished model. TRELLIS itself makes about 400,000, a "
                                       "higher number keeps them all. Unwrapping so many takes a few minutes")
    keep_loaded: BoolProperty(name="Keep Loaded",
                              description="The next model starts at once, but about 5 GB of RAM stay occupied")
    structure_guidance: FloatProperty(name="Shape Fit", default=7.5, min=0, max=10,
                                      description="How closely the rough shape follows the image")
    detail_guidance: FloatProperty(name="Detail Fit", default=3.0, min=0, max=10,
                                   description="How closely details and colors follow the image")
    seed: IntProperty(name="Seed", default=1, min=0, description="Another seed gives another variant of the model")
    random_seed: BoolProperty(name="Random Seed", default=False, description="Take a new seed for every run")
    tries: IntProperty(
        name="Shape Tries", default=2, min=1, max=12, soft_max=6,
        description="TRELLIS builds this many rough shapes and goes on with the one whose outline fits the photos "
                    "best. That sorts out bad shapes, but each try takes time")
    facets: BoolProperty(
        name="Smooth Facets", default=True,
        description="TRELLIS.2 builds round shapes out of flat facets, like a low-poly model. This makes them round. "
                    "Hard edges, seams and small details stay")
    fur: BoolProperty(
        name="Smooth Fur", default=True,
        description="Give fur one soft, closed surface instead of thousands of single hairs, which would tear when the "
                    "triangles are reduced. The raw model keeps all hairs")
    size: FloatProperty(name="Size", default=1.0, min=0.001, soft_max=100, unit='LENGTH',
                        description="Largest dimension of the model in the scene")
    raw: BoolProperty(name="Keep Raw Model", default=False,
                      description="Also save the dense model that the finished one is made from: about 400,000 "
                                  "triangles from TRELLIS, many millions from TRELLIS.2. In the scene it is a hidden "
                                  "object with the same place and size, ready for baking")


class TrellisPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    folder: StringProperty(
        name="Engine Folder", subtype='DIR_PATH', default=str(Path.home() / "TrellisEngine"), update=folder_changed,
        description="Python, PyTorch, TRELLIS, its weights, the log and the generated models. Takes about 11 GB")

    def draw(self, context):
        column = self.layout.column()
        column.enabled = not state.busy
        column.prop(self, "folder")


# --------------------------------------------------------------------------- operators


class Idle:
    """Operators that must wait until the running job ends."""

    @classmethod
    def poll(cls, context):
        return not state.busy


class TRELLIS_OT_check(Idle, bpy.types.Operator):
    """Look at the hardware and at the files of the engine again"""
    bl_idname = "trellis_ui.check"
    bl_label = "Check Again"

    def execute(self, context):
        start_check()
        return {'FINISHED'}


class TRELLIS_OT_download(bpy.types.Operator):
    """Download and install what the chosen model still needs. Can be stopped and continued at any time"""
    bl_idname = "trellis_ui.download"
    bl_label = "Download"

    @classmethod
    def poll(cls, context):
        if not bpy.app.online_access:
            cls.poll_message_set("Allow online access first")
        return bpy.app.online_access and not state.busy and bool(missing(context.scene.trellis_ui))

    def execute(self, context):
        start_setup({status.part.key for status in missing(context.scene.trellis_ui)})
        return {'FINISHED'}


class TRELLIS_OT_test(Idle, bpy.types.Operator):
    """Start the engine and try every GPU module, the result appears in the log"""
    bl_idname = "trellis_ui.test"
    bl_label = "Test Engine"

    def execute(self, context):
        start_setup()
        return {'FINISHED'}


class TRELLIS_OT_add_photos(bpy.types.Operator):
    """Add photos of the same object from other sides, TRELLIS then has less to invent. You can select several files"""
    bl_idname = "trellis_ui.add_photos"
    bl_label = "Add Photos"
    bl_options = {'UNDO'}
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    filter_image: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})
    display_type: EnumProperty(items=(('THUMBNAIL', "Thumbnails", "", 3),), default='THUMBNAIL',
                               options={'HIDDEN', 'SKIP_SAVE'})              # how the file browser starts

    @classmethod
    def poll(cls, context):
        props = context.scene.trellis_ui
        if len(props.photos) + bool(props.image) >= MAX_PHOTOS:
            cls.poll_message_set(f"TRELLIS gets up to {MAX_PHOTOS} photos")
            return False
        return state.busy != "generate"

    def invoke(self, context, event):
        image = context.scene.trellis_ui.image
        if image and image_path(image).is_file():
            self.directory = str(image_path(image).parent)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        props = context.scene.trellis_ui
        known = {Path(photo.path).resolve() for photo in props.photos}
        if props.image:
            known.add(image_path(props.image).resolve())
        paths = [Path(self.directory, file.name) for file in self.files]
        paths = [path for path in paths
                 if path.suffix.lower() in PHOTO_TYPES and path.is_file() and path.resolve() not in known]
        if not paths:
            self.report({'WARNING'}, "No new photos chosen (JPG, PNG, WebP, TIFF or BMP)")
            return {'CANCELLED'}
        room = MAX_PHOTOS - len(props.photos) - bool(props.image)
        if len(paths) > room:                          # a walk around the object: evenly spaced picks show all sides
            self.report({'INFO'}, f"TRELLIS gets up to {MAX_PHOTOS} photos: took {room} of {len(paths)}, evenly spaced")
            paths = [paths[i * len(paths) // room] for i in range(room)]
        if not props.image:
            props.image = bpy.data.images.load(str(paths.pop(0)), check_existing=True)
        for path in paths:
            props.photos.add().path = str(path)
        return {'FINISHED'}


class TRELLIS_OT_remove_photo(bpy.types.Operator):
    bl_idname = "trellis_ui.remove_photo"
    bl_label = "Remove Photo"
    bl_options = {'UNDO', 'INTERNAL'}
    index: IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return "Remove all additional photos" if properties.index < 0 else "Remove this photo"

    def execute(self, context):
        photos = context.scene.trellis_ui.photos
        photos.clear() if self.index < 0 else photos.remove(self.index)
        return {'FINISHED'}


class TRELLIS_OT_generate(bpy.types.Operator):
    """Generate a model and add it at the 3D cursor"""
    bl_idname = "trellis_ui.generate"
    bl_label = "Generate"

    @classmethod
    def poll(cls, context):
        props = context.scene.trellis_ui
        if props.source == 'TEXT' and not props.prompt.strip():
            cls.poll_message_set("Write a text first")
        elif props.source == 'PHOTOS' and not props.image:
            cls.poll_message_set("Choose an image first")
        elif state.files is None or missing(props):
            cls.poll_message_set("Parts of the engine are not installed yet")
        else:
            return not state.busy
        return False

    def execute(self, context):
        props, root = context.scene.trellis_ui, engine_root()
        if props.random_seed:
            props.seed = random.randrange(2 ** 31)
        by_text = props.source == 'TEXT'
        name = textwrap.shorten(text_of(props), 40, placeholder="") if by_text else Path(props.image.name).stem
        name = name or "Model"
        outputs = root / "outputs"
        outputs.mkdir(exist_ok=True)
        try:
            paths = photos_for_engine(props, outputs)
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        settings, safe_name = settings_of(props), re.sub(r"[^\w-]+", "_", name)
        names = [] if by_text else [props.image.name, *(Path(photo.path).name for photo in props.photos)]
        state.job = dict(settings, images=paths, name=name, names=names,
                         output=str(outputs / f"{safe_name}_{time.strftime('%Y%m%d_%H%M%S')}"))
        begin("generate", "Starting the engine")
        text = f'"{settings["prompt"]}"'
        source = f"the text {text}" if by_text else names[0] + (f" with the hint {text}" if settings["prompt"] else "")
        add_line(f"{'TRELLIS.2' if is_second(props) else 'TRELLIS'}: generating from {source}, seed {props.seed}, "
                 f"{f'best of {settings['tries']} rough shapes, ' if settings['tries'] > 1 else ''}"
                 f"{', '.join(describe(settings, len(paths)))}")
        try:
            if state.worker is None:
                state.worker = Worker(root, state.hardware.index if state.hardware else 0)
            state.worker.keep = settings["keep_loaded"]
            state.worker.send(state.job)
        except OSError as error:
            state.worker = None
            finish(f"The engine does not start: {error}")
        return {'FINISHED'}


class TRELLIS_OT_cancel(bpy.types.Operator):
    """Stop the running job. A download continues later from the same place"""
    bl_idname = "trellis_ui.cancel"
    bl_label = "Cancel"

    def execute(self, context):
        if state.setup:
            state.setup.stop()
            state.text = "Stopping"
        elif state.busy == "generate":
            stop_worker()
            finish()
            add_line("Cancelled")
        return {'FINISHED'}


class TRELLIS_OT_log(bpy.types.Operator):
    bl_idname = "trellis_ui.log"
    bl_label = "Log"
    action: EnumProperty(items=(
        ('COPY', "Copy", "Copy the log to the clipboard"),
        ('OPEN', "Open File", "Open the log file in the default text editor"),
        ('CLEAR', "Clear", "Empty the list. The file keeps everything")))

    @classmethod
    def description(cls, context, properties):
        return cls.bl_rna.properties["action"].enum_items[properties.action].description

    def execute(self, context):
        if self.action == 'COPY':
            context.window_manager.clipboard = "\n".join(text for text, _error in state.lines)
            self.report({'INFO'}, "Log copied")
        elif self.action == 'CLEAR':
            state.lines.clear()
            sync_log()
        elif log_file().is_file():
            bpy.ops.wm.path_open(filepath=str(log_file()))
        else:
            self.report({'WARNING'}, "The log file appears when the engine folder is created")
        return {'FINISHED'}


class TRELLIS_OT_outputs(bpy.types.Operator):
    """Open the folder with all generated models (GLB, texture, cut-out image)"""
    bl_idname = "trellis_ui.outputs"
    bl_label = "Open Models Folder"

    @classmethod
    def poll(cls, context):
        return (engine_root() / "outputs").is_dir()

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=str(engine_root() / "outputs"))
        return {'FINISHED'}


# --------------------------------------------------------------------------- panels


def columns(context):
    """How many characters fit into one row of the sidebar."""
    letter = 7 * (context.preferences.system.ui_scale or 1)
    return max(int(context.region.width / letter) - 5, 20)


def paragraph(layout, context, text, icon='NONE'):
    """Labels do not wrap, so long texts are split by the width of the sidebar."""
    column = layout.column(align=True)
    column.scale_y = 0.85
    for i, line in enumerate(textwrap.wrap(text, columns(context) - 3 * (icon != 'NONE')) or [""]):
        column.label(text=line, icon=icon if i == 0 else 'BLANK1' if icon != 'NONE' else 'NONE')


def draw_download(layout, context, parts):
    """The button, or the switch that Blender requires before an add-on may go online."""
    if any(status.part.key == "second" for status in parts):
        paragraph(layout, context, "With DINOv3 by Meta. By downloading it you accept its license")
        layout.operator("wm.url_open", text="Read the License", icon='URL').url = DINO_LICENSE
    if not bpy.app.online_access:
        layout.prop(context.preferences.system, "use_online_access", text="Allow Online Access")
    row = layout.row()
    row.scale_y = 1.4
    row.operator("trellis_ui.download", icon='IMPORT',
                 text=f"Download {engine.megabytes(sum(status.left for status in parts))}")


def draw_text(layout, context, props, name, placeholder):
    """A text field shows only the start of a long text, so the whole text is repeated below."""
    layout.prop(props, name, text="", icon='TEXT', placeholder=placeholder)
    text = getattr(props, name).strip()
    if len(text) > columns(context) - 6:
        below = layout.column()
        below.active = False
        paragraph(below, context, text)


def draw_photos(layout, context, props):
    """The additional photos as small pictures, three in a row, and the buttons to add and remove them."""
    if props.photos:
        unit = 20 * (context.preferences.system.ui_scale or 1)                # height of a button
        grid = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for i, photo in enumerate(props.photos):
            cell = grid.column(align=True)
            cell.template_icon((thumbnails.get(photo.path) or thumbnails.load(photo.path, photo.path, 'IMAGE')).icon_id,
                               scale=max((context.region.width / unit - 2.5) / 3, 2))
            cell.operator("trellis_ui.remove_photo", text="", icon='X').index = i
    row = layout.row(align=True)
    row.operator("trellis_ui.add_photos", icon='ADD')
    if props.photos:
        row.operator("trellis_ui.remove_photo", text="", icon='TRASH').index = -1


class TrellisPanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Trellis"


class TRELLIS_PT_main(TrellisPanel, bpy.types.Panel):
    bl_label = "Trellis"

    def draw(self, context):
        layout, props = self.layout, context.scene.trellis_ui
        state.check_wanted = not state.checked         # pump() starts the check, draw() must not change anything
        column = layout.column()
        column.enabled = state.busy != "generate"
        column.row().prop(props, "source", expand=True)
        if props.source == 'TEXT':
            draw_text(column, context, props, "prompt", "Describe one object")
        else:
            column.row().prop(props, "model", expand=True)
            column.template_ID_preview(props, "image", open="image.open", rows=3, cols=6)
            draw_photos(column, context, props)
            draw_text(column, context, props, "hint", "Text hint, optional")

        parts = missing(props)
        if state.busy:
            row = layout.row(align=True)
            row.scale_y = 1.4
            row.progress(factor=state.progress, text=f"{state.progress:.0%}    {clock(time.time() - state.started)}")
            if state.busy != "check":
                row.operator("trellis_ui.cancel", text="", icon='X')
            paragraph(layout, context, state.text)
        elif parts:
            box = layout.box()
            names = " and ".join(status.part.title for status in parts) if len(parts) < 4 else f"{len(parts)} parts"
            paragraph(box, context, f"Still to download: {names}", 'INFO')
            draw_download(box, context, parts)
        else:
            row = layout.row()
            row.scale_y = 1.6
            photos = len(props.photos) + 1 if props.source == 'PHOTOS' else 0
            row.operator("trellis_ui.generate", icon='MESH_MONKEY',
                         text=f"Generate from {photos} Photos" if photos > 1 else "Generate")

        if state.error:
            box = layout.box()
            box.alert = True
            paragraph(box, context, state.error, 'ERROR')
        elif state.result:
            paragraph(layout, context, state.result, 'CHECKMARK')
            if state.hint:
                paragraph(layout, context, state.hint, 'INFO')


class TRELLIS_PT_settings(TrellisPanel, bpy.types.Panel):
    bl_label = "Settings"
    bl_parent_id = "TRELLIS_PT_main"

    def draw(self, context):
        layout, props = self.layout, context.scene.trellis_ui
        layout.enabled = state.busy != "generate"
        layout.prop(props, "auto")
        if props.auto:
            best = settings_of(props)
            column = layout.column(align=True)
            column.scale_y = 0.85
            photos = len(props.photos) + 1 if props.source == 'PHOTOS' else 0
            for line in (f"{best['tier']} preset", *describe(best, photos)):
                column.label(text=line, icon='BLANK1')
        layout.use_property_split = True
        layout.use_property_decorate = False
        if not props.auto:
            column = layout.column()
            if props.photos and props.source == 'PHOTOS':
                column.prop(props, "mix")
            if is_second(props):
                column.row().prop(props, "resolution", expand=True)
                column.prop(props, "steps_2")
                column.prop(props, "structure_guidance")
            else:
                column.row().prop(props, "precision", expand=True)
                column.prop(props, "steps")
                if props.source == 'PHOTOS':
                    column.prop(props, "structure_guidance")
                    column.prop(props, "detail_guidance")
            column.prop(props, "texture")
            column.prop(props, "triangles")
            if not is_second(props):
                column.prop(props, "keep_loaded")
        column = layout.column()
        if props.source == 'TEXT':
            column.prop(props, "prompt_strength")
        elif text_of(props):
            column.prop(props, "hint_strength")
        row = column.row(align=True)
        field = row.row(align=True)
        field.enabled = not props.random_seed
        field.prop(props, "seed")
        row.prop(props, "random_seed", text="", icon='FILE_REFRESH')
        if props.source == 'PHOTOS':
            column.prop(props, "tries")
        if is_second(props):
            row = column.row(align=True, heading="Smooth")
            row.prop(props, "facets", text="Facets", toggle=True)
            row.prop(props, "fur", text="Fur", toggle=True)
        column.prop(props, "size")
        column.prop(props, "raw")


class TRELLIS_PT_setup(TrellisPanel, bpy.types.Panel):
    bl_label = "Setup"
    bl_parent_id = "TRELLIS_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, hw = self.layout, state.hardware
        if hw:
            column = layout.column(align=True)
            column.scale_y = 0.85
            column.label(text=hw.gpu.replace("NVIDIA ", "").replace("GeForce ", "") or "No NVIDIA GPU", icon='MEMORY')
            if hw.gpu:
                column.label(text=f"{hw.vram:.0f} GB, {hw.vram_free:.1f} GB free", icon='BLANK1')
                column.label(text=f"Driver {hw.driver}", icon='BLANK1')
            column.label(text=f"{hw.ram:.0f} GB of RAM", icon='SYSTEM')
            column.label(text=f"{hw.disk_free:.0f} GB free on disk", icon='DISK_DRIVE')
            for problem in hw.problems:
                row = layout.column()
                row.alert = True
                paragraph(row, context, problem, 'ERROR')

        parts = missing(context.scene.trellis_ui)
        box = layout.box().column(align=True)
        for status in state.files or ():
            row = box.row()
            wanted = status in parts
            row.label(text=status.part.title, icon='CHECKMARK' if status.ok else 'X' if wanted else 'RADIOBUT_OFF')
            side = row.row()
            side.alignment = 'RIGHT'
            side.active = False
            started = status.note and not status.note.startswith("0 ")
            side.label(text=status.note if status.ok or started else engine.megabytes(status.part.size))

        column = layout.column()
        column.enabled = not state.busy
        column.prop(preferences(), "folder", text="")
        row = column.row(align=True)
        row.operator("trellis_ui.check", text="Check", icon='FILE_REFRESH')
        if state.files and not parts:
            row.operator("trellis_ui.test", icon='PLAY')


class TRELLIS_UL_log(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index):
        layout.alert = item.error
        layout.label(text=item.text)


class TRELLIS_PT_log(TrellisPanel, bpy.types.Panel):
    bl_label = "Log"
    bl_parent_id = "TRELLIS_PT_main"

    def draw(self, context):
        layout, manager = self.layout, context.window_manager
        state.columns = columns(context) - 3           # leaves room for the scroll bar
        layout.template_list("TRELLIS_UL_log", "", manager, "trellis_ui_log", manager, "trellis_ui_log_index",
                             rows=7)
        row = layout.row(align=True)
        row.operator("trellis_ui.log", text="Copy", icon='COPYDOWN').action = 'COPY'
        row.operator("trellis_ui.log", text="Open File", icon='TEXT').action = 'OPEN'
        row.operator("trellis_ui.log", text="", icon='TRASH').action = 'CLEAR'
        layout.operator("trellis_ui.outputs", icon='FILE_FOLDER')


# --------------------------------------------------------------------------- registration

classes = (TRELLIS_PG_line, TRELLIS_PG_photo, TRELLIS_PG_settings, TrellisPreferences, TRELLIS_OT_check,
           TRELLIS_OT_download, TRELLIS_OT_test, TRELLIS_OT_add_photos, TRELLIS_OT_remove_photo, TRELLIS_OT_generate,
           TRELLIS_OT_cancel, TRELLIS_OT_log, TRELLIS_OT_outputs, TRELLIS_UL_log, TRELLIS_PT_main, TRELLIS_PT_settings,
           TRELLIS_PT_setup, TRELLIS_PT_log)


def register():
    global thumbnails
    thumbnails = bpy.utils.previews.new()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.trellis_ui = PointerProperty(type=TRELLIS_PG_settings)
    bpy.types.WindowManager.trellis_ui_log = CollectionProperty(type=TRELLIS_PG_line)
    bpy.types.WindowManager.trellis_ui_log_index = IntProperty()
    bpy.app.timers.register(pump, first_interval=0.5, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(pump):
        bpy.app.timers.unregister(pump)
    if state.setup:
        state.setup.stop()
    stop_worker()
    del bpy.types.WindowManager.trellis_ui_log_index
    del bpy.types.WindowManager.trellis_ui_log
    del bpy.types.Scene.trellis_ui
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    bpy.utils.previews.remove(thumbnails)
