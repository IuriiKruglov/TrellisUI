"""
Trellis UI - generation engine.

Runs in the engine's own Python 3.11, never inside Blender. The add-on starts it, writes one JSON
object per line to its stdin and reads its stdout: lines that contain MARK carry a JSON message,
every other line is plain log text.

    python worker.py --home <engine folder>            wait for jobs
    python worker.py --home <engine folder> --check    import and try every GPU module, then exit

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later. bake_texture() and export() follow trellis/utils/postprocessing_utils.py
from microsoft/TRELLIS (MIT, see licenses/TRELLIS.txt).
"""
import argparse
import contextlib
import itertools
import json
import os
import queue
import sys
import threading
import time
import traceback
import types
import warnings
from pathlib import Path

MARK = "@trellis@"
AGREE = 0.15, 0.35                                     # see Guide.compare()
SEEN = 0.25                                           # share of a text hint in the rough shape where photos show it
BAKE_STEPS = 2500
SHARP = 60                                            # edges above this angle stay sharp, the same in __init__.py
MOST_VOXELS = 49_152                                  # blocks of 16 x 16 x 16 voxels, the limit of TRELLIS.2
Y_UP = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]             # turns Z-up points into the Y-up points of glTF
messages = commands = None                            # pipes to and from the add-on, see prepare_environment()


class UserError(Exception):
    """A problem that is explained to the user as is, without a traceback."""


def send(kind, **data):
    messages.write(f"{MARK}{json.dumps(dict(data, kind=kind))}\n")
    messages.flush()


def log(text):
    print(text, flush=True)


# ------------------------------------------------------------------------------ progress


class Stage:
    """One step of a run: moves the progress bar from `start` to `end`, logs time and peak video memory."""
    current = None

    def __init__(self, title, start, end):
        self.title, self.start, self.end, self.sent = title, start, end, 0.0
        self.expected = 0                             # length of loops that do not know it themselves

    def __enter__(self):
        import torch
        Stage.current = self
        torch.cuda.reset_peak_memory_stats()
        self.time = time.time()
        send("progress", value=self.start, text=self.title)
        return self

    def update(self, done, total):
        now = time.time()
        if now - self.sent > 0.2 or done == total:
            self.sent = now
            value = self.start + (self.end - self.start) * done / max(total, 1)
            send("progress", value=value, text=f"{self.title} {done}/{total}")

    def __exit__(self, error, *_):
        import torch
        if error is None:
            peak = torch.cuda.max_memory_reserved() / 1024 ** 3
            log(f"{self.title}: {time.time() - self.time:.1f} s, peak video memory {peak:.1f} GB")


def track(items, total=None, **_):
    """Stands in for tqdm inside the TRELLIS modules and feeds the add-on's progress bar."""
    stage = Stage.current
    total = total or (len(items) if hasattr(items, "__len__") else stage.expected if stage else 0)
    for i, item in enumerate(items, 1):
        yield item
        if total and stage:
            stage.update(i, total)


# ------------------------------------------------------------------------------- setup


def prepare_environment(home):
    """Everything that has to be in place before TRELLIS is imported."""
    global messages, commands
    messages = os.fdopen(os.dup(1), "w", encoding="utf-8")     # only send() writes here
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)               # chatter printed by C++ libraries
    sys.stdout = sys.stderr                                    # Python prints become log lines
    # A thread will wait on the pipe with the jobs. On Windows every DLL that starts up asks for the type of the
    # standard input, and that question hangs while somebody waits on the same handle. So stdin becomes empty.
    commands = os.fdopen(os.dup(0), encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.environ.update(ATTN_BACKEND="xformers", SPCONV_ALGO="native", MPLBACKEND="Agg",
                      MPLCONFIGDIR=str(home / "runtime" / "matplotlib"),
                      XFORMERS_FORCE_DISABLE_TRITON="1",      # an optional part, xformers complains without it
                      XFORMERS_DISABLED="1")          # read by DINOv2 only: it is small and needs no xformers
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(home / "code"))

    # TRELLIS imports these two at start-up. kaolin serves one assertion helper, rembg is replaced by cut_out().
    kaolin, utils, testing = (types.ModuleType(n) for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"))
    testing.check_tensor = lambda t, shape, throw=True: \
        t.ndim == len(shape) and all(n is None or n == m for n, m in zip(shape, t.shape))
    sys.modules.update({"kaolin": kaolin, "kaolin.utils": utils, "kaolin.utils.testing": testing,
                        "rembg": types.ModuleType("rembg")})


@contextlib.contextmanager
def no_random_init():
    """New layers skip random initialisation: the checkpoint overwrites every weight anyway."""
    from torch.nn import init
    names = ("uniform_", "normal_", "constant_", "ones_", "zeros_", "xavier_uniform_", "kaiming_uniform_",
             "trunc_normal_")
    saved = {n: getattr(init, n) for n in names}
    for n in names:
        setattr(init, n, lambda tensor, *a, **k: tensor)
    try:
        yield
    finally:
        for n, function in saved.items():
            setattr(init, n, function)


# ------------------------------------------------------------------------------- engine

# Files in the folder "models". Photos and text have networks of their own for the shape and for the details, everything
# else is shared. TRELLIS.2 brings its own networks, only the decoder of the rough shape is the same.
SECOND = "TRELLIS.2 "
NETWORKS = {
    "photo reader": "dinov2_vitl14_reg4_pretrain",
    "photo shape": "ckpts/ss_flow_img_dit_L_16l8_fp16",
    "photo details": "ckpts/slat_flow_img_dit_L_64l8p2_fp16",
    "text shape": "ckpts/ss_flow_txt_dit_XL_16l8_fp16",
    "text details": "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16",
    "shape decoder": "ckpts/ss_dec_conv3d_16l8_fp16",
    "mesh decoder": "ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
    "color decoder": "ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16",
    SECOND + "photo reader": "dinov3/model",
    SECOND + "rough shape": "trellis2/ckpts/ss_flow_img_dit_1_3B_64_bf16",
    SECOND + "shape 512": "trellis2/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
    SECOND + "shape 1024": "trellis2/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
    SECOND + "surface 512": "trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16",
    SECOND + "surface 1024": "trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
    SECOND + "shape decoder": "trellis2/ckpts/shape_dec_next_dc_f16c32_fp16",
    SECOND + "surface decoder": "trellis2/ckpts/tex_dec_next_dc_f16c32_fp16",
}
# Mean and spread of the latents that hold the details. Photo and text model share them, so they can work together.
LATENTS = ((-2.1687545776367188, -0.004347046371549368, -0.13352349400520325, -0.08418072760105133,
            -0.5271206498146057, 0.7238689064979553, -1.1414450407028198, 1.2039363384246826),
           (2.377650737762451, 2.386378288269043, 2.124418020248413, 2.1748552322387695,
            2.663944721221924, 2.371192216873169, 2.6217446327209473, 2.684523105621338))


class Guide:
    """
    A network and what it is asked for: photos or a text. Guidance compares the answer with the answer to `nothing` and
    goes on in this direction, `strength` says how far. TRELLIS.2 then brings the result back towards the spread that it
    had without guidance (rescale). The settings are those of the official pipelines.
    """

    def __init__(self, network, wishes, nothing, strength, interval, weights=None, rescale=0.0):
        self.network, self.wishes, self.nothing = network, wishes, nothing
        self.strength, self.interval, self.rescale = strength, interval, rescale
        self.weights = weights                        # function of the step, or None: compare() finds them
        self.trust, self.history = [1.0] * len(wishes), []

    def ask(self, x, time, wish):
        """The direction from noise to the finished model, as the network sees it."""
        import torch
        return self.network(x, torch.tensor([1000 * time], dtype=torch.float32, device="cuda"), wish)

    def compare(self, answers, nothing):
        """
        TRELLIS gets no camera positions, it guesses for every photo by itself how the object stands. Some photos make
        it turn the object around, others show another pose, and the mean of such answers has four arms. So a photo
        counts as far as it pulls into the same direction as the main photo, from not at all to fully. The comparison
        is made anew in every step: once the pose is settled, most photos agree.
        """
        import torch
        pulls = [(answer - nothing).flatten().float() for answer in answers]
        alike = [float(torch.dot(pulls[0], pull) / (pulls[0].norm() * pull.norm() + 1e-9)) for pull in pulls[1:]]
        low, high = AGREE
        self.trust = [1.0] + [min(max((value - low) / (high - low), 0.0), 1.0) for value in alike]
        self.history.append(self.trust)

    def settled(self):
        """How far every photo was trusted in the last comparisons, when the pose was settled."""
        last = self.history[-max(len(self.history) // 5, 1):] or [self.trust]
        return [value if value > 0.1 else 0.0 for value in (sum(column) / len(last) for column in zip(*last))]

    def answer(self, x, step, time):
        """The weighted mean of the answers for the single photos, with guidance."""
        guided = self.strength and self.interval[0] <= time <= self.interval[1]
        nothing = self.ask(x, time, self.nothing) if guided else None
        weights = self.weights(step) if self.weights else [1.0] * len(self.wishes)
        answers = [self.ask(x, time, wish) if weight else None for wish, weight in zip(self.wishes, weights)]
        if not self.weights and len(answers) > 1:
            if guided:
                self.compare(answers, nothing)
            weights = self.trust
        parts = [answer * (weight / sum(weights)) for answer, weight in zip(answers, weights) if weight]
        answer = sum(parts[1:], parts[0])
        if not guided:
            return answer
        result = (1 + self.strength) * answer - self.strength * nothing
        if self.rescale:
            spread, wide = ((x - time * way).std() for way in (answer, result))
            # x - time * way is the finished model as it looks from here, only its spread changes
            result = (x - (x - time * result) * (1 + self.rescale * (spread / wide - 1))) / time
        return result

    def push(self, x, time):
        """Only the pull of guidance, to be added to the answer of another guide."""
        if self.interval[0] <= time <= self.interval[1]:
            return self.strength * (self.ask(x, time, self.wishes[0]) - self.ask(x, time, self.nothing))


def sample(x, steps, guide, hint=None, stretch=3, where=None):
    """
    From noise (time 1) to a finished latent (time 0) in straight steps, the short ones first. where: gets the
    finished model as it looks from here and says how much the hint counts in every part of it.
    """
    import numpy as np
    times = np.linspace(1, 0, steps + 1)
    times = stretch * times / (1 + (stretch - 1) * times)
    for step, (time, after) in enumerate(itertools.pairwise(times)):
        direction = guide.answer(x, step, time)
        pull = hint and hint.push(x, time)
        if pull is not None:
            direction = direction + (pull * where(x - time * direction) if where else pull)
        x = x - (time - after) * direction
        Stage.current.update(step + 1, steps)
    return x


def open_places(views, trust):
    """
    1 for each of the 64 x 64 x 64 cells of the rough shape that no photo shows, 0 for the others. A text hint is there
    for what the photos leave open. With the same strength everywhere, it would change what they show, and it would
    grow things in front, where nothing is.
    """
    import torch
    return torch.stack([view.hidden for view, share in zip(views, trust) if share > 0.5]).all(0).float()


def without_specks(voxels):
    """Loose groups of a few voxels are mistakes of the rough shape. Left in, they become floating crumbs."""
    import numpy as np
    import torch
    from scipy import ndimage
    cube = np.zeros((64, 64, 64), bool)
    places = voxels[:, 1:].cpu().numpy()
    cube[tuple(places.T)] = True
    groups, _ = ndimage.label(cube, np.ones((3, 3, 3)))
    group = groups[tuple(places.T)]
    keep = np.bincount(group)[group] >= max(0.004 * len(places), 2)
    return voxels[torch.from_numpy(keep).to(voxels.device)]


class Engine:
    def __init__(self, home):
        self.home, self.half = home, None
        self.keep = False                             # do the networks wait in RAM for the next run?
        self.networks = {}
        self.remover = None                           # IS-Net, loaded only while photos are prepared

    def start(self, half, keep):
        """Checks the GPU and the free memory. The networks are loaded when their work begins."""
        import torch
        if not torch.cuda.is_available():
            raise UserError("PyTorch does not see the NVIDIA GPU. Update the graphics driver and restart the PC.")
        self.keep = keep
        if self.half != half or not keep:
            self.networks.clear()
        self.half = half
        torch.cuda.empty_cache()
        free, total = (n / 1024 ** 3 for n in torch.cuda.mem_get_info())
        log(f"{torch.cuda.get_device_name(0)}: {free:.1f} of {total:.1f} GB of video memory free")
        if free < 4:
            log("Little video memory is free. If the run fails, close other programs that use the GPU")
        # Without this choice PyTorch may fall back to a way of attention that needs hundreds of GB for many voxels.
        torch.backends.cuda.enable_math_sdp(False)

    def load(self, name):
        """From the disk straight into the video memory, RAM is scarce on laptops."""
        import torch
        from safetensors.torch import load_file
        path = self.home / "models" / NETWORKS[name]
        if name.startswith(SECOND):
            return self.load_second(name, path, load_file(path.with_suffix(".safetensors"), device="cuda"))
        with no_random_init():
            if name == "photo reader":
                from dinov2.hub.backbones import dinov2_vitl14_reg
                network = dinov2_vitl14_reg(pretrained=False)
                weights = torch.load(path.with_suffix(".pth"), map_location="cuda", weights_only=True, mmap=True)
            else:
                from trellis import models
                config = json.loads(path.with_suffix(".json").read_text())
                network = getattr(models, config["name"].removeprefix("Elastic"))(**config["args"])
                weights = load_file(path.with_suffix(".safetensors"), device="cuda")
        network.load_state_dict(weights, assign=True)
        network = network.eval()
        # TRELLIS' own files are in half precision, except for the first and the last layers.
        return network.to(torch.float16) if self.half else network

    def load_second(self, name, path, weights):
        """
        TRELLIS.2 stores everything in 16 bit, but computes the first and last layers and all scales in 32 bit. Older
        cards know only one of the two 16-bit formats in hardware.
        """
        import torch
        import trellis2
        if name.endswith("reader"):
            with torch.device("meta"):
                network = trellis2.PhotoReader()
            assert not network.load_state_dict(weights, strict=False, assign=True).missing_keys
            return network.float().eval()
        config = json.loads(path.with_suffix(".json").read_text())["args"]
        with torch.device("meta"):
            network = (trellis2.Decoder if name.endswith("decoder") else trellis2.Transformer)(**config)
        network.load_state_dict(weights, assign=True)
        kind = next(iter(weights.values())).dtype
        if kind == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
            kind = torch.float16
        for place, part in network.named_modules():
            inner = place.startswith(("blocks", "output_layer")) and hasattr(part, "weight") and "norm" not in place
            for weight in part.parameters(recurse=False):
                weight.data = weight.data.to(kind if inner else torch.float32)
        return network.eval()

    @contextlib.contextmanager
    def on_gpu(self, *names):
        """Lends networks for a while. Afterwards they make room: they wait in RAM for the next run, or are gone."""
        import torch
        started, new = time.time(), [name for name in names if name not in self.networks]
        for name in names:
            if name in new:
                send("progress", text=f"Loading: {name}")
                self.networks[name] = self.load(name)
            self.networks[name].cuda()
        if new:
            log(f"Loaded {' and '.join(new)} in {time.time() - started:.1f} s")
        try:
            yield [self.networks[name] for name in names]
        finally:
            for name in names:
                if self.keep and not name.startswith(SECOND):              # those would need 13 GB of RAM
                    self.networks[name].cpu()
                else:                                 # frees the memory even if somebody still holds the network
                    self.networks.pop(name).to("meta")
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------- photos and text

    def cut_out(self, image):
        """
        Remove the background with IS-Net on the CPU. The stock U2-Net loses thin parts such as rotor blades: on the
        TRELLIS sample images IS-Net matches the true outline at 0.98 against 0.92 (intersection over union).
        """
        import numpy as np
        import onnxruntime
        from PIL import Image
        x = np.asarray(image.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
        x = (x / max(x.max(), 1e-6) - 0.5).transpose(2, 0, 1)[None]
        if self.remover is None:
            self.remover = onnxruntime.InferenceSession(str(self.home / "models" / "isnet-general-use.onnx"),
                                                        providers=["CPUExecutionProvider"])
        mask = self.remover.run(None, {self.remover.get_inputs()[0].name: x})[0][0, 0]
        mask = (mask - mask.min()) / max(mask.max() - mask.min(), 1e-6)
        mask = Image.fromarray((mask * 255).astype(np.uint8)).resize(image.size, Image.Resampling.LANCZOS)
        image.putalpha(mask)
        return image

    def read_image(self, path, second=False):
        """The photo as TRELLIS wants it, black around the object, and the outline of the object."""
        import numpy as np
        import outline
        from PIL import Image, ImageOps
        if path.endswith(".npy"):                     # pixels taken from an image that exists only in Blender
            image = Image.fromarray(np.load(path))
        else:
            image = ImageOps.exif_transpose(Image.open(path))
            transparent = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
            image = image.convert("RGBA" if transparent else "RGB")
        image.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
        if image.mode != "RGBA" or np.asarray(image)[..., 3].min() == 255:
            log("Removing the background")
            image = self.cut_out(image.convert("RGB"))
        rows, columns = np.nonzero(np.asarray(image)[..., 3] > 0.8 * 255)
        if not len(rows):
            name = "the image" if path.endswith(".npy") else Path(path).name
            raise UserError(f"No object found in {name}. Use a picture with one clear object, or a transparent PNG.")
        # Crop to the object, from the full photo: a small object in a large photo keeps all its details.
        # TRELLIS.2 wants no space around the object, TRELLIS a little.
        x, y = (columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2
        half = max(int(max(np.ptp(columns), np.ptp(rows)) * (1 if second else 1.2)) // 2, 1)
        image = image.crop((x - half, y - half, x + half, y + half))
        pixels = np.asarray(image).astype(np.float32) / 255
        photo = Image.fromarray((pixels[..., :3] * pixels[..., 3:] * 255).astype(np.uint8))
        image.thumbnail((1024, 1024))
        opaque = np.asarray(image)[..., 3] > 127
        return photo.resize((1024, 1024) if second else (518, 518), Image.Resampling.LANCZOS), outline.of_photo(opaque)

    def understand_photos(self, photos, sizes, second=False):
        """
        What the photo reader sees in photos with `sizes` pixels per edge: 1374 x 1024 features for every photo with
        518 pixels, or with the reader of TRELLIS.2 1029 (512 pixels) and 4101 (1024 pixels).
        """
        import numpy as np
        import torch
        from PIL import Image
        from torchvision.transforms.functional import normalize
        with self.on_gpu((SECOND if second else "") + "photo reader") as (reader,):
            found, kind = [], reader.patch_embed.proj.weight.dtype
            for size in sizes:
                features = []
                for photo in photos:
                    photo = photo.resize((size, size), Image.Resampling.LANCZOS) if photo.width != size else photo
                    pixels = torch.from_numpy(np.array(photo).astype(np.float32) / 255).permute(2, 0, 1)[None]
                    pixels = normalize(pixels.to("cuda", kind), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                    features.append(reader(pixels) if second else reader(pixels, is_training=True)["x_prenorm"])
                features = torch.cat(features)
                found.append(features if second else torch.nn.functional.layer_norm(features, features.shape[-1:]))
            return found

    def understand_text(self, text):
        """What CLIP reads: 77 x 768 features, and the same for an empty text."""
        import prompt
        models = self.home / "models"
        return prompt.encode([text, ""], models / "clip_l.safetensors", models / "bpe_simple_vocab_16e6.txt.gz").cuda()

    # ------------------------------------------------------------------- run

    def rough_shape(self, job, bar, seen, words, outlines):
        """
        The rough shape whose outline fits the photos best: voxels in a grid of 64 x 64 x 64. Also returns how well it
        matches every photo, how far every photo was trusted and what it shows.
        """
        import outline
        import torch
        second, count = job["resolution"] > 0, len(outlines)
        cells = torch.cartesian_prod(*[torch.arange(16, device="cuda")] * 3)
        names = [SECOND + "rough shape" if second else "photo shape"] * bool(count)
        names += ["text shape"] * (words is not None)

        def by_voxels(x, time, wish):
            """The network of TRELLIS.2 wants a list of voxels, the shape is a cube of 16 x 16 x 16."""
            return networks[0](x[0].flatten(1).T, time, wish[0], cells).T.reshape(x.shape)

        def by_text(x, time, wish):
            """The text network belongs to TRELLIS, but the rough shapes of both models are written in the same way."""
            return networks[-1](x.to(next(networks[-1].parameters()).dtype), time, wish).to(x.dtype)

        def solid(latent):
            return decoder(latent.to(next(decoder.parameters()).dtype)) > 0

        def where(latent):
            """Where the hint counts, as the shape looks now. A cell of the latent stands for 4 x 4 x 4 voxels."""
            cube = solid(latent)[0, 0]
            for view in views:
                # The main photo rarely shows the back, which TRELLIS turns towards +Y. The others show other sides.
                view.look(cube, 0.0 if view is views[0] else views[0].yaw)
            hidden = torch.nn.functional.avg_pool3d(open_places(views, guides[0].trust)[None, None], 4)
            return (SEEN + (1 - SEEN) * hidden).to(latent.dtype)

        tries, best = job["tries"], None
        with self.on_gpu(*names, "shape decoder") as (*networks, decoder):
            start, end = bar["rough"]
            for i in range(tries):
                torch.manual_seed(job["seed"] + 100_003 * i)
                views = [outline.View(photo) for photo in outlines]
                # The photos lead and a text only pushes. Without photos the text leads.
                guides = []
                if count:
                    network, strength = networks[0], job["structure_guidance"]
                    guides.append(Guide(by_voxels, seen.split(1), torch.zeros_like(seen[:1]), strength - 1, (0.6, 1.0),
                                        rescale=0.7) if second else
                                  Guide(network, seen.split(1), torch.zeros_like(seen[:1]), strength, (0.5, 1.0)))
                if words is not None:
                    guides.append(Guide(by_text, [words[:1]], words[1:], job["text_guidance"], (0.5, 0.95)))
                with Stage(f"Rough shape {i + 1} of {tries}" if tries > 1 else "Rough shape",
                           start + (end - start) * i / tries, start + (end - start) * (i + 1) / tries):
                    kind = torch.float32 if second else next(networks[0].parameters()).dtype
                    noise = torch.randn(1, 8, 16, 16, 16, dtype=kind).cuda()
                    latent = sample(noise, job["steps"], *guides, stretch=5 if second else 3, where=where)
                    voxels = torch.argwhere(solid(latent))[:, [0, 2, 3, 4]]
                if len(voxels) == 0:
                    log("  empty")
                    continue
                voxels, trust = without_specks(voxels.int()), guides[0].settled()
                # What a hint adds spoils the match, so what counts then is the match before that
                matches = [max(outline.camera(voxels[:, 1:], view.photo)[0], view.overlap) for view in views]
                # The main photo gives one half of the score, the other photos share the other half
                others = [match * share for match, share in zip(matches[1:], trust[1:])]
                score = matches[0] + sum(others) / max(sum(trust[1:]), 0.5) if count else 0
                log(f"  {len(voxels):,} voxels" + (", match with the photos: " + ", ".join(
                    f"{name} {match:.0%}" for name, match in zip(job["names"], matches)) if count else ""))
                if best is None or score > best[0]:
                    best = score, voxels, matches, trust, views, i, torch.get_rng_state()
        if best is None:
            raise UserError("TRELLIS found no object. Try another seed, another text or a clearer image.")
        _, voxels, matches, trust, views, i, state = best
        if tries > 1:
            log(f"Rough shape {i + 1} fits best")
        for name, share in zip(job["names"][1:], trust[1:]):
            if share < 0.5:
                log(f"{name} disagrees with the main photo and counts only {share:.0%}")
        torch.set_rng_state(state)                    # the details then do not depend on the number of tries
        return voxels, matches, trust, views

    def first_model(self, job, bar, voxels, seen, words, shares, views, trust):
        """TRELLIS after the rough shape: details, mesh and Gaussians. Returns what export() needs."""
        import numpy as np
        import torch
        from trellis.modules.sparse import SparseTensor
        from trellis.utils import postprocessing_utils, render_utils
        postprocessing_utils.tqdm = render_utils.tqdm = track
        names = ["photo details"] * (seen is not None) + ["text details"] * (words is not None)
        with self.on_gpu(*names) as networks, Stage("Details", *bar["details"]):
            guides, where = [], None
            if seen is not None:
                guides.append(Guide(networks[0], seen.split(1), torch.zeros_like(seen[:1]), job["detail_guidance"],
                                    (0.5, 1.0), shares))
            if words is not None:
                guides.append(Guide(networks[-1], [words[:1]], words[1:], job["text_guidance"], (0.5, 0.95)))
            noise = torch.randn(len(voxels), 8, dtype=next(networks[0].parameters()).dtype).cuda()
            noise = SparseTensor(feats=noise, coords=voxels)
            if len(guides) > 1:
                part = open_places(views, trust)[voxels[:, 1:].long().unbind(1)]
                where = lambda latent: latent.replace(part[:, None].to(latent.dtype))
            latent = sample(noise, job["steps"], *guides, where=where)
            mean, spread = (torch.tensor(values, device="cuda")[None] for values in LATENTS)
            latent = latent * spread + mean
        with Stage("Decoding the model", *bar["decode"]):
            with self.on_gpu("mesh decoder") as (decoder,):
                model = decoder(latent)[0]
            with self.on_gpu("color decoder") as (decoder,):
                gaussian = decoder(latent)[0]
        if not model.success:
            raise UserError("TRELLIS returned an empty model. Try another seed or a clearer image.")
        vertices, faces = model.vertices.float().cpu().numpy(), model.faces.cpu().numpy().astype(np.int32)
        del model
        torch.cuda.empty_cache()
        log(f"Raw model: {len(faces):,} triangles")
        if job["raw"]:
            self.save_raw(job["output"], vertices, faces)
        vertices, faces, split = self.build_mesh(vertices, faces, job["triangles"], bar)
        return vertices, faces, split, self.bake_texture(vertices, split, gaussian, job["texture"], bar), None

    def second_model(self, job, bar, voxels, seen, shares):
        """
        TRELLIS.2 after the rough shape. First comes the shape for a cube of 512 voxels per edge. For more, its
        decoder says where finer voxels are needed, and a second network fills these. The next network gives them
        colour, metal, roughness and opacity. Returns what export() needs.
        """
        import torch
        about = json.loads((self.home / "models" / "trellis2" / "pipeline.json").read_text())["args"]
        fine, edge = job["resolution"] > 512, 32
        places = torch.unique(voxels[:, 1:] // 2, dim=0)

        def spread(latent, what):
            """From the numbers of the networks to those of the decoders."""
            values = about[f"{what}_slat_normalization"]
            return latent * torch.tensor(values["std"], device="cuda") + torch.tensor(values["mean"], device="cuda")

        def fill(what, features, strength, interval, rescale, known=None):
            """32 numbers for every voxel, made from noise. `known` are numbers that the network gets in addition."""
            with self.on_gpu(SECOND + what) as (network,):
                def ask(x, time, wish):
                    return network(x if known is None else torch.cat([x, known], 1), time, wish[0], places)
                guide = Guide(ask, features.split(1), torch.zeros_like(features[:1]), strength - 1, interval, shares,
                              rescale)
                return sample(torch.randn(len(places), 32).cuda(), job["steps"], guide)

        settings = job["structure_guidance"], (0.6, 1.0), 0.5
        with Stage("Shape", *bar["shape"]):
            shape = fill("shape 512", seen[0], *settings)
        if fine:
            with Stage("Finer shape", *bar["finer"]):
                with self.on_gpu(SECOND + "shape decoder") as (decoder,):
                    finer = decoder(spread(shape, "shape"), places, 32, only_places=True)
                for edge in range(job["resolution"] // 16, 63, -8):       # coarser until the voxels are few enough
                    places = torch.unique(((finer + 0.5) / 512 * edge).int(), dim=0)
                    if len(places) < MOST_VOXELS:
                        break
                del finer
                log(f"  {len(places):,} blocks of voxels, resolution {edge * 16}")
                shape = fill("shape 1024", seen[1], *settings)
        with Stage("Colors and materials", *bar["surface"]):
            surface = fill(f"surface {1024 if fine else 512}", seen[-1], 1.0, (0.6, 0.9), 0.0, shape)
        with Stage("Decoding the shape", *bar["decode"]), self.on_gpu(SECOND + "shape decoder") as (decoder,):
            form, grid, parts = decoder(spread(shape, "shape"), places, edge)
        with Stage("Decoding the colors", *bar["colours"]), self.on_gpu(SECOND + "surface decoder") as (decoder,):
            values = (decoder(spread(surface, "tex"), places, edge, parts)[0].float() * 0.5 + 0.5).clamp(0, 1)
        result = [form, grid, values]
        del parts, form, grid, values
        return self.finish_second(job, bar, result)

    def finish_second(self, job, bar, result):
        """
        From voxels to the finished model. result: a list with 7 numbers for the surface in every voxel, the grid of
        the voxels, and their colour, metal, roughness and opacity. It is emptied, because nobody else may keep them:
        they fill a large part of the video memory.
        """
        import mesh
        import numpy as np
        import skin
        import torch
        form, grid, values = result
        result.clear()
        with Stage("Finding the surface", *bar["skin"]) as stage:
            clear, values = skin.glass(values, grid), values.cpu().numpy()
            torch.cuda.empty_cache()
            if clear.any():
                log("  there is glass, so what lies behind it is kept")
            shell, size = skin.Shell(form, grid, clear, step=stage.update), grid.size
            del form, grid
            vertices, faces, voxel = shell.surface()
        if not len(faces):
            raise UserError("TRELLIS.2 returned an empty model. Try another seed or a clearer image.")
        cover = None
        if job["facets"] or job["fur"]:
            import smooth
            with Stage("Smoothing", *bar["smooth"]):
                try:
                    vertices, cover = smooth.improve(shell, vertices, faces, job["facets"], job["fur"])
                except torch.cuda.OutOfMemoryError:
                    log("  not enough video memory for that, so the model stays as TRELLIS.2 made it")
                if cover:
                    log("  there is fur: the finished model gets a soft cover instead of single hairs")
                    cover = [array.cpu().numpy() for array in cover]
        del shell
        vertices, faces, voxel = (array.cpu().numpy() for array in (vertices, faces, voxel))
        torch.cuda.empty_cache()
        with Stage("Cleaning the mesh", *bar["clean"]):
            values = mesh.fill(values[voxel], voxel >= 0, faces)                   # points in gaps have no voxel
            old, (vertices, faces) = len(vertices), mesh.close(vertices, faces)
            values = np.pad(values, ((0, len(vertices) - old), (0, 0)))
            values = mesh.fill(values, np.arange(len(vertices)) < old, faces)
            log(f"  raw model: {len(faces):,} triangles")
            if job["raw"]:
                self.save_raw(job["output"], vertices, faces, values)
            low, low_faces = mesh.reduce(*(mesh.close(*cover) if cover else (vertices, faces)), job["triangles"])
        with Stage(f"Unwrapping {len(low_faces):,} triangles", *bar["unwrap"]):
            split = mesh.unwrap(low, low_faces)
        with Stage("Texture", *bar["bake"]):
            texture, material = self.paint(low, low_faces, split, vertices, faces, values, 1 / size, job["texture"])
        return low, low_faces, split, texture, material

    @staticmethod
    def time_table(job):
        """
        {step: (start, end)} on the progress bar. The seconds were measured on a laptop with an RTX 3070, what counts
        are their proportions.
        """
        photos, steps, size = len(job["images"]), job["steps"], job["resolution"]
        calls = (photos if job["mix"] == "AVERAGE" else 1) + 0.75
        if size:
            fine = {512: 0, 1024: 1, 1536: 2.4}[size]
            seconds = dict(start=9, photos=1.5 * photos, read=4, rough=steps * job["tries"] * 0.3 * (photos + 0.75),
                           shape=4 + steps * 0.4 * calls, finer=(6 + steps * 3 * calls) * fine,
                           surface=4 + steps * (0.4 + 3 * fine) * (calls - 0.75), decode=2 + 3 * fine,
                           colours=2 + 2 * fine, skin=4 + 6 * fine, smooth=2 + 5 * fine, clean=4 + 15 * fine,
                           unwrap=2 + job["triangles"] / 25_000, bake=10, save=3)
        else:
            text = (1.6 if not photos else 1.2) * bool(job["prompt"])
            each = steps * bool(photos)
            seconds = dict(start=9, photos=1.5 * photos, read=3,
                           rough=job["tries"] * (0.24 * each * (photos + 0.75) + 0.4 * steps * text),
                           details=0.16 * each * calls + 0.3 * steps * text, decode=2, clean=7,
                           unwrap=2 + job["triangles"] / 25_000, views=3, bake=36, save=2)
        total, table, start = sum(seconds.values()), {}, 0
        for name, length in seconds.items():
            table[name] = start / total, (start + length) / total
            start += length
        return table

    def run(self, job):
        import numpy as np
        import torch
        from PIL import Image
        started, bar, second = time.time(), self.time_table(job), job["resolution"] > 0
        send("progress", value=0.01, text="Loading TRELLIS")
        self.start(job["half"], job["keep_loaded"])
        photos, outlines, count = [], [], len(job["images"])
        for i, path in enumerate(job["images"], 1):
            send("progress", value=bar["photos"][0],
                 text=f"Preparing photo {i} of {count}" if count > 1 else "Preparing the image")
            photo, shape = self.read_image(path, second)
            photos.append(photo)
            outlines.append(shape)
        self.remover = None
        if photos:
            sheet = Image.new("RGB", (sum(photo.width for photo in photos), photos[0].height))
            for i, photo in enumerate(photos):
                sheet.paste(photo, (i * photo.width, 0))
            sheet.save(job["output"] + "_input.png")
        np.random.seed(job["seed"] % 2 ** 32)
        with torch.no_grad():
            seen = words = None
            with Stage("Reading", *bar["read"]):
                if photos:
                    sizes = [518] if not second else [512, 1024] if job["resolution"] > 512 else [512]
                    seen = self.understand_photos(photos, sizes, second)
                if job["prompt"]:
                    words = self.understand_text(job["prompt"])
            voxels, matches, trust, views = self.rough_shape(job, bar, seen and seen[0], words, outlines)
            used = [i for i, share in enumerate(trust) if share]

            def shares(step):
                """The weight of every photo after the rough shape: as far as it was trusted, or one photo per step."""
                return trust if job["mix"] == "AVERAGE" else [float(i == used[step % len(used)]) for i in range(count)]

            if second:
                pieces = self.second_model(job, bar, voxels, seen, shares)
            else:
                pieces = self.first_model(job, bar, voxels, seen and seen[0], words, shares, views, trust)
        torch.cuda.empty_cache()
        with Stage("Saving", *bar["save"]):
            self.export(job["output"], *pieces)
        log(f"Done in {time.time() - started:.0f} s")
        send("done", triangles=len(pieces[1]), matches=matches, trust=trust)

    # ------------------------------------------------------------------- mesh and texture

    @staticmethod
    def save_raw(output, vertices, faces, values=None):
        """
        The model as it comes out of TRELLIS, many times denser than the finished one and without texture. TRELLIS.2
        gives every vertex a colour.
        """
        import mesh
        import numpy as np
        import trimesh
        vertices, _ = mesh.put_back(vertices, faces)
        colours = {} if values is None else dict(colours=(values[:, :3] * 255 + 0.5).astype(np.uint8))
        np.savez(output + "_raw.npz", vertices=vertices, faces=faces, **colours)
        trimesh.Trimesh(vertices @ np.array(Y_UP), faces, process=False, vertex_colors=colours.get("colours")).export(
            output + "_raw.glb", include_normals=True)

    @staticmethod
    def build_mesh(vertices, faces, triangles, bar):
        """Simplify, remove hidden faces, close holes, unwrap."""
        import mesh
        import numpy as np
        from trellis.utils.postprocessing_utils import postprocess_mesh
        with Stage("Cleaning the mesh", *bar["clean"]):
            # Hidden faces are found on a mesh twice as dense as requested, the rest is then reduced to the exact number
            ratio = min(max(1 - 2 * triangles / len(faces), 0.0), 0.999)
            vertices, faces = mesh.reduce(vertices, faces, 2 * triangles)
            vertices, faces = postprocess_mesh(vertices, faces, simplify=False,
                                               fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - ratio)))
            vertices, faces = mesh.reduce(vertices, faces, triangles)
        with Stage(f"Unwrapping {len(faces):,} triangles", *bar["unwrap"]):
            return vertices, faces, mesh.unwrap(vertices, faces)

    @staticmethod
    def bake_texture(vertices, split, gaussian, size, bar, views=100, resolution=1024):
        """
        Fit a texture to renders of the Gaussian model (the "opt" mode of TRELLIS).
        The stock version samples the texture for every pixel of a view in every step. Here only the pixels that show
        the model are kept, the result is the same with much less video memory and work.
        """
        import numpy as np
        import nvdiffrast.torch as dr
        import torch
        import torch.nn.functional as F
        import utils3d
        from scipy.ndimage import distance_transform_edt
        from trellis.utils.render_utils import render_multiview
        source, faces, uvs = split
        vertices = torch.tensor(vertices[source], dtype=torch.float32, device="cuda")
        faces = torch.tensor(faces.astype(np.int32), device="cuda")
        uvs = torch.tensor(uvs, dtype=torch.float32, device="cuda")
        context = utils3d.torch.RastContext(backend="cuda")

        def rows(values, width=1024):                 # nvdiffrast wants a picture, so the pixels are put into one
            return F.pad(values, (0, 0, 0, -len(values) % width)).view(1, -1, width, values.shape[-1])

        shots = []
        with Stage("Rendering views", *bar["views"]) as stage, torch.no_grad():
            stage.expected = views
            for image, extrinsics, intrinsics in zip(*render_multiview(gaussian, resolution, views)):
                target = torch.from_numpy(image[::-1].copy()).cuda()
                raster = utils3d.torch.rasterize_triangle_faces(
                    context, vertices[None], faces, resolution, resolution, uv=uvs[None],
                    view=utils3d.torch.extrinsics_to_view(extrinsics),
                    projection=utils3d.torch.intrinsics_to_perspective(intrinsics, 0.1, 10.0))
                shown = (target > 0).any(-1) & (raster["mask"][0].flip(0) > 0)
                if shown.any():
                    shots.append((rows(raster["uv"][0][shown]), rows(raster["uv_dr"][0][shown]),
                                  target[shown].float() / 255))
        if not shots:
            raise UserError("TRELLIS returned a model without colors. Try another seed.")
        with Stage("Baking the texture", *bar["bake"]), torch.enable_grad():
            texture = torch.nn.Parameter(torch.zeros((1, size, size, 3), device="cuda"))
            optimizer = torch.optim.Adam([texture], betas=(0.5, 0.9), lr=1e-2, fused=True)
            for step in range(BAKE_STEPS):
                uv, uv_change, target = shots[np.random.randint(len(shots))]
                optimizer.zero_grad()
                render = dr.texture(texture, uv, uv_change)[0].reshape(-1, 3)[:len(target)]
                loss = F.l1_loss(render, target)
                loss = loss + 0.01 * (F.l1_loss(texture[:, :-1], texture[:, 1:]) +
                                      F.l1_loss(texture[:, :, :-1], texture[:, :, 1:]))
                loss.backward()
                optimizer.step()
                optimizer.param_groups[0]["lr"] = 1e-5 + 0.5 * (1e-2 - 1e-5) * (1 + np.cos(np.pi * step / BAKE_STEPS))
                if step % 50 == 49:
                    torch.cuda.synchronize()          # keeps the progress bar honest and Cancel quick
                    Stage.current.update(step + 1, BAKE_STEPS)
            with torch.no_grad():
                covered = utils3d.torch.rasterize_triangle_faces(
                    context, (uvs * 2 - 1)[None], faces, size, size)["mask"][0].cpu().numpy() > 0
            pixels = (texture[0].flip(0).detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            # Extend the colours past the UV islands, so that mipmaps show no seams.
            nearest = distance_transform_edt(~covered, return_distances=False, return_indices=True)
            return pixels[tuple(nearest)]

    @staticmethod
    def paint(vertices, faces, split, raw, raw_faces, values, voxel, size):
        """
        The textures of a TRELLIS.2 model. Every voxel has a colour, so nothing has to be rendered or fitted: a pixel
        gets the values of the raw mesh at its place. Returns the colour picture, with opacity if there is any glass
        (all else is opaque), and a picture with roughness in green and metal in blue, as glTF wants it.
        """
        import mesh
        import numpy as np
        from scipy.ndimage import distance_transform_edt
        source, corners, uvs = split
        face, share = mesh.texels(uvs, corners, size)
        covered = face >= 0
        face = face[covered]
        places = np.einsum("nk,nkc->nc", share, vertices[source[corners[face]]]).astype(np.float32)
        *_, normals = mesh.corners_and_normals(vertices, faces)
        # A pixel that is larger than a voxel gets the mean of all voxels in it, otherwise fine patterns would flicker
        pixel = (np.linalg.norm(normals, axis=1).sum() / 2 / max(covered.sum(), 1)) ** 0.5
        picture = np.zeros((size, size, values.shape[1]), np.float32)
        picture[covered] = mesh.transfer(places, normals[face], raw, raw_faces, values, max(voxel, pixel),
                                         near=8 if pixel <= voxel else 24)
        glass = places[:, 0] > mesh.ASIDE / 2
        picture[covered, 5] = np.where(glass, picture[covered, 5], 1)
        # Extend the colours past the UV islands, so that mipmaps show no seams.
        nearest = distance_transform_edt(~covered, return_distances=False, return_indices=True)
        picture = (picture[tuple(nearest)][::-1] * 255 + 0.5).clip(0, 255).astype(np.uint8)
        material = np.stack([np.full((size, size), 255, np.uint8), picture[..., 4], picture[..., 3]], -1)
        return picture[..., [0, 1, 2, 5] if glass.any() else [0, 1, 2]].copy(), material

    @staticmethod
    def export(output, vertices, faces, split, texture, material):
        """The finished model: numbers and pictures for Blender, a GLB file for everything else."""
        import mesh
        import numpy as np
        import trimesh
        from PIL import Image
        source, corners, uvs = split
        # In a GLB file, a vertex has one place in the texture and one normal. At seams and sharp edges it is split.
        normals = np.round(mesh.corner_normals(vertices, faces, SHARP), 3) + 0.0
        vertices, glass = mesh.put_back(vertices, faces)
        image = Image.fromarray(texture)
        image.save(output + ".png")
        look = dict(metallicFactor=0.0, roughnessFactor=1.0)
        if material is not None:
            material = Image.fromarray(material)
            material.save(output + "_material.png")
            look = dict(metallicFactor=1.0, roughnessFactor=1.0, metallicRoughnessTexture=material)
        np.savez(output + ".npz", vertices=vertices.astype(np.float32), faces=faces.astype(np.int32),
                 uvs=uvs[corners].astype(np.float32), glass=glass)
        turn, scene, name = np.array(Y_UP), trimesh.Scene(), Path(output).name
        for title, some, mode in (name, ~glass, "OPAQUE"), (f"{name}_glass", glass, "BLEND"):
            if some.any():
                corner = corners[some].ravel()
                _, first, corner_ = np.unique(np.column_stack([corner, normals[some].reshape(-1, 3)]), axis=0,
                                              return_index=True, return_inverse=True)
                paint = trimesh.visual.material.PBRMaterial(name=title, baseColorTexture=image, alphaMode=mode, **look)
                scene.add_geometry(trimesh.Trimesh(
                    vertices[source[corner[first]]] @ turn, corner_.reshape(-1, 3), process=False,
                    vertex_normals=normals[some].reshape(-1, 3)[first] @ turn,
                    visual=trimesh.visual.TextureVisuals(uv=uvs[corner[first]], material=paint)),
                    node_name=title, geom_name=title)
        scene.export(output + ".glb", include_normals=True)


# ------------------------------------------------------------------------------- self-check


def check(home):
    """Try each module on its own, so that a broken one is named."""
    import torch

    def gpu():
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch does not see the GPU, update the NVIDIA driver")
        torch.zeros(8, device="cuda").sum().item()
        return f"PyTorch {torch.__version__}, {torch.cuda.get_device_name(0)}"

    def attention():
        import xformers
        import xformers.ops
        q = torch.rand(1, 64, 4, 16, device="cuda", dtype=torch.float16)
        xformers.ops.memory_efficient_attention(q, q, q)
        return f"xformers {xformers.__version__}"

    def sparse():
        import spconv.pytorch as spconv
        xyz = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
        xyz = torch.cat([torch.zeros(64, 1), xyz], 1).int().cuda()
        layer = spconv.SubMConv3d(8, 8, 3, algo=spconv.ConvAlgo.Native).cuda()
        layer(spconv.SparseConvTensor(torch.rand(64, 8, device="cuda"), xyz, [4, 4, 4], 1))
        return "spconv"

    def raster():
        import nvdiffrast.torch as dr
        corners = torch.tensor([[[-1, -1, 0, 1], [1, -1, 0, 1], [0, 1, 0, 1]]], dtype=torch.float32, device="cuda")
        triangle = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
        dr.rasterize(dr.RasterizeCudaContext(), corners, triangle, [64, 64])
        return "nvdiffrast"

    def splats():
        import diff_gaussian_rasterization
        return "diff_gaussian_rasterization"

    def background():
        import onnxruntime
        onnxruntime.InferenceSession(str(home / "models" / "isnet-general-use.onnx"),
                                     providers=["CPUExecutionProvider"])
        return "background remover"

    def trellis():
        import dinov2.hub.backbones
        import trellis.models
        import trellis.utils.postprocessing_utils
        import trellis.utils.render_utils
        return "TRELLIS code"

    def meshes():
        import mesh
        import skin
        import smooth
        import trellis2
        corners = torch.cartesian_prod(*[torch.arange(33)] * 3)
        dark = ((corners > 8) & (corners < 24)).all(1).reshape(33, 33, 33).cuda()           # a box
        around = dark.unfold(0, 2, 1).unfold(1, 2, 1).unfold(2, 2, 1).flatten(3)            # 8 corners of every voxel
        places = (around.any(3) & ~around.all(3)).nonzero()
        around = around[tuple(places.T)]
        cut = around[:, [3, 5, 6]] != around[:, 7:]                                         # as the decoder gives them
        values = torch.cat([torch.zeros_like(cut), cut * 2.0 - 1, torch.zeros_like(cut[:, :1])], 1)
        shell = skin.Shell(values, trellis2.Grid(places.int(), 32), directions=16)
        vertices, faces, _ = shell.surface()
        vertices, _ = smooth.improve(shell, vertices, faces, True, True)
        vertices, faces = mesh.reduce(*mesh.close(vertices.cpu().numpy(), faces.cpu().numpy()), 500)
        assert 0 < len(faces) <= 500 and len(mesh.unwrap(vertices, faces)[1]) == len(faces)
        return "mesh tools"

    def text():
        assert Engine(home).understand_text("a photo of a cat").isfinite().all()
        return "text encoder"

    def second():
        from PIL import Image
        with torch.no_grad():
            seen, = Engine(home).understand_photos([Image.new("RGB", (512, 512), "grey")], [512], True)
        assert seen.isfinite().all()
        return "photo reader of TRELLIS.2"

    failed = []
    tests = [gpu, attention, sparse, raster, splats, meshes, background, trellis]
    if (home / "models" / "clip_l.safetensors").is_file():
        tests.append(text)
    if (home / "models" / "dinov3" / "model.safetensors").is_file():
        tests.append(second)
    for test in tests:
        try:
            log(f"  works: {test()}")
        except Exception as error:
            failed.append(test.__name__)
            log(f"  FAILED: {test.__name__}: {type(error).__name__}: {error}")
    return failed


# ------------------------------------------------------------------------------- main


def report(error):
    if isinstance(error, UserError):
        return send("error", text=str(error))
    text = f"{type(error).__name__}: {error}"
    log(traceback.format_exc())
    if "out of memory" in text.lower():
        text = ("Not enough video memory. Close other programs that use the GPU. If that is not enough, choose half "
                "precision for TRELLIS or a lower resolution for TRELLIS.2.")
    send("error", text=text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    prepare_environment(options.home)
    if options.check:
        sys.exit(1 if check(options.home) else 0)

    jobs = queue.Queue()

    def listen():
        for line in commands:
            if line.strip():
                jobs.put(json.loads(line))
        os._exit(0)                                   # Blender closed the pipe: stop at once, even in mid-run

    threading.Thread(target=listen, daemon=True).start()
    engine = Engine(options.home)
    while True:
        job = jobs.get()
        try:
            engine.run(job)
        except Exception as error:
            report(error)
            if not isinstance(error, UserError):
                os._exit(1)                           # the GPU may be in any state, the next run gets a new process


if __name__ == "__main__":
    main()
