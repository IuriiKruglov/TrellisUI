"""
Trellis UI - engine folder: what has to be there, how to get it, and what this PC can run.
No bpy in this file, everything here may run in a background thread.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import ctypes
import hashlib
import http.client
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent
GB = 1024 ** 3
WINDOWS = sys.platform == "win32"
PYTHON = "runtime/python.exe" if WINDOWS else "runtime/bin/python3"
SITE = "runtime/Lib/site-packages" if WINDOWS else "runtime/lib/python3.11/site-packages"
NO_WINDOW = {"creationflags": 0x08000000} if WINDOWS else {}
LONGEST_PATH = 118                      # longest file name inside the PyTorch package
MIN_DRIVER = (528, 33)                  # CUDA 12.x on Windows

# --------------------------------------------------------------------------- what is needed

HF = "https://huggingface.co/microsoft/TRELLIS-image-large/resolve/25e0d31ffbebe4b5a97464dd851910efc3002d96/"
HF_TEXT = "https://huggingface.co/microsoft/TRELLIS-text-xlarge/resolve/e0b00432b8e3a8ecee0df806ab1df9f7281f2be4/"
HF_2 = "https://huggingface.co/microsoft/TRELLIS.2-4B/resolve/af44b45f2e35a493886929c6d786e563ec68364d/"
HF_DINO3 = ("https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/resolve/"
            "3653d393df9fd16a9c1bae8a6c5a514f683b70ce/")
HF_CLIP = "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5/"
CLIP_CODE = "https://raw.githubusercontent.com/openai/CLIP/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/"
TORCH = "https://download.pytorch.org/whl/cu128/"
TORCH_MIRROR = "https://download-r2.pytorch.org/whl/cu128/"
FORK = "IgorAherne/trellis-stable-projectorz", "90c829db922cb4a4333442aa583a69e48ddc88bc"
DINO = "facebookresearch/dinov2", "e1277af2ba9496fbadf7aec6eba56e8d882d1e35"
UTILS3D = "EasternJournalist/utils3d", "9a4eb15e4021b67b12c460c7057d642626897ec8"
FLEXICUBES = "MaxtirError/FlexiCubes", "815e075a2a400d06c48d94c347674344ed6ae5c5"


@dataclass(frozen=True)
class File:
    path: str                           # inside the engine folder
    urls: tuple
    size: int = 0                       # 0: the server does not tell, e.g. for source archives
    sha256: str = ""

    def present(self, root):
        path = root / self.path
        return path.is_file() and (not self.size or path.stat().st_size == self.size)

    @property
    def verifiable(self):
        """Whether a file or a part of it that is already on the disk can be trusted."""
        return bool(self.size or self.sha256)


def _github(repo, name):
    return File(f"downloads/{name}.zip", (f"https://codeload.github.com/{repo[0]}/zip/{repo[1]}",))


def _weight(name, size, sha256="", source=HF, folder=""):
    return File(f"models/{folder}{name}", (source + name,), size, sha256)


def _second(name, size, sha256, config):
    """A network of TRELLIS.2: the weights and a small file with its dimensions."""
    return (_weight(f"ckpts/{name}.json", config, source=HF_2, folder="trellis2/"),
            _weight(f"ckpts/{name}.safetensors", size, sha256, HF_2, "trellis2/"))


def _wheel(name, size, sha256):
    quoted = name.replace("+", "%2B")
    return File(f"downloads/{name}", (TORCH + quoted, TORCH_MIRROR + quoted), size, sha256)


@dataclass
class Part:
    key: str
    title: str
    size: int                           # download size, for the progress bar and the button
    files: tuple = ()
    packages: dict = field(default_factory=dict)


def _requirements():
    lines = (HERE / "requirements.txt").read_text().split()
    return dict(line.split("==") for line in lines)


ROUGH_DECODER = (                       # TRELLIS and TRELLIS.2 share it
    _weight("ckpts/ss_dec_conv3d_16l8_fp16.json", 245),
    _weight("ckpts/ss_dec_conv3d_16l8_fp16.safetensors", 147_591_972,
            "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a"))
PARTS = [
    Part("python", "Python 3.11", 26_080_223, (
        File("downloads/python.tar.gz", (
            "https://github.com/astral-sh/python-build-standalone/releases/download/20260303/"
            "cpython-3.11.15+20260303-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",),
            26_080_223, "05272c1b0dce6ac310ec821872391da642a91278a33d0472df8bf57390e48239"),)),
    Part("torch", "PyTorch 2.7", 3_420_000_000, (
        _wheel("torch-2.7.0+cu128-cp311-cp311-win_amd64.whl", 0,
               "bf88f647d76d79da9556ca55df49e45aff1d66c12797886364343179dd09a36c"),
        _wheel("torchvision-0.22.0+cu128-cp311-cp311-win_amd64.whl", 0,
               "f5dae1307c34813425c0b753530c035e1cc72af0bded395d1ba64dcb2872889f"),
        _wheel("xformers-0.0.30-cp311-cp311-win_amd64.whl", 0,
               "8b639361742031783488bfdcce5df64b0d713f30ac573e2dabc453de3948b4ac")),
        {"torch": "2.7.0+cu128", "torchvision": "0.22.0+cu128", "xformers": "0.0.30"}),
    Part("packages", "Packages", 204_000_000, (), _requirements()),
    Part("code", "TRELLIS code", 82_100_000, (
        _github(FORK, "trellis"), _github(DINO, "dinov2"), _github(UTILS3D, "utils3d"),
        *(File(f"downloads/{name}", (f"https://raw.githubusercontent.com/{FLEXICUBES[0]}/{FLEXICUBES[1]}/{name}",),
               size, sha) for name, size, sha in (
            ("flexicubes.py", 20945, "fe443b5225680969c706644931a4f723e7137ce8007758c1870b6841af2d4238"),
            ("tables.py", 40967, "de9535d097dc7df266a8e8098efbe6f46d923287536d5f7f7ee924171267c442")))),
        {"cumm-cu128": "0.7.13", "spconv-cu128": "2.3.8", "nvdiffrast": "0.3.3",
         "diff-gaussian-rasterization": "0.0.0"}),
    Part("weights", "TRELLIS model", 2_835_476_586, (
        _weight("pipeline.json", 1987),
        _weight("ckpts/ss_flow_img_dit_L_16l8_fp16.json", 385),
        _weight("ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors", 1_130_770_840,
                "96dc6bfd4136fd950af564dd16b4ae533c9ba6af8f26c670646b2a9f2789b1db"),
        *ROUGH_DECODER,
        _weight("ckpts/slat_flow_img_dit_L_64l8p2_fp16.json", 442),
        _weight("ckpts/slat_flow_img_dit_L_64l8p2_fp16.safetensors", 1_203_755_136,
                "693fb2a58ad497bd222007301eeec49d14d60f8c12d2f2f00c221fa747b4c66c"),
        _weight("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.json", 372),
        _weight("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors", 181_903_412,
                "3e87aba94b5786407eb06d0502c1ed0885a0027a3f2b8537bfe15b0a92c01859"),
        _weight("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.json", 843),
        _weight("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors", 171_450_952,
                "38c84bcef5ce0af1f48b1b5558dabc7575a13346043c41a7e0610f1fa619a161"))),
    Part("dinov2", "DINOv2 model", 1_217_607_321, (
        File("models/dinov2_vitl14_reg4_pretrain.pth", (
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
            "https://huggingface.co/facebook/ShapeR/resolve/main/dinov2_vitl14_reg4_pretrain.pth"),
            1_217_607_321, "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"),)),
    Part("isnet", "IS-Net model", 178_648_008, (
        File("models/isnet-general-use.onnx",
             ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",),
             178_648_008, "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"),)),
    Part("text", "Text model", 4_374_972_129, (
        _weight("ckpts/ss_flow_txt_dit_XL_16l8_fp16.json", 419, source=HF_TEXT),
        _weight("ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors", 1_976_327_512,
                "154317b61e89f97270a1d34cfee52c1ce1d07c831f533b5c878a3a0e991dfc05", HF_TEXT),
        _weight("ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.json", 441, source=HF_TEXT),
        _weight("ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors", 2_151_142_688,
                "4819e388063d58f3a7f0939836ec435fed262cd8a0565226ce8e43da1bbfa55e", HF_TEXT),
        _weight("clip_l.safetensors", 246_144_152,
                "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd", HF_CLIP),
        _weight("bpe_simple_vocab_16e6.txt.gz", 1_356_917,
                "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a", CLIP_CODE))),
    Part("second", "TRELLIS.2 model", 8_426_098_009, (
        *ROUGH_DECODER,
        _weight("pipeline.json", 4186, source=HF_2, folder="trellis2/"),
        _weight("model.safetensors", 1_212_548_648,
                "56df97c299afea2ffa1eb90f866e8a290f452e227e732fef32a9eb9e8b52027f", HF_DINO3, "dinov3/"),
        *_second("ss_flow_img_dit_1_3B_64_bf16", 2_584_426_920,
                 "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6", 467),
        *_second("slat_flow_img2shape_dit_1_3B_512_bf16", 2_584_574_424,
                 "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f", 458),
        *_second("shape_dec_next_dc_f16c32_fp16", 948_490_494,
                 "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581", 678),
        *_second("tex_dec_next_dc_f16c32_fp16", 948_458_812,
                 "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c", 705))),
    Part("second 512", "TRELLIS.2, 512", 2_584_673_186,
         _second("slat_flow_imgshape2tex_dit_1_3B_512_bf16", 2_584_672_728,
                 "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d", 458)),
    Part("second 1024", "TRELLIS.2, 1024+", 5_169_248_068, (
        *_second("slat_flow_img2shape_dit_1_3B_1024_bf16", 2_584_574_424,
                 "07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd", 458),
        *_second("slat_flow_imgshape2tex_dit_1_3B_1024_bf16", 2_584_672_728,
                 "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686", 458))),
]


def needed(resolution=0, text=False):
    """The keys of the parts that a run needs. `resolution` is that of TRELLIS.2, 0 means TRELLIS."""
    keys = {"python", "torch", "packages", "code", "isnet"}
    if resolution:
        keys |= {"second", "second 512" if resolution < 1024 else "second 1024"}
    else:
        keys |= {"weights", "dinov2"}
    return keys | {"text"} if text else keys


def megabytes(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def code_version():
    """Changes when a pinned source revision or the mesh patch changes, so that the code is installed again."""
    patch = hashlib.sha256((HERE / "cube2mesh.py").read_bytes()).hexdigest()
    return " ".join([FORK[1][:9], DINO[1][:9], UTILS3D[1][:9], FLEXICUBES[1][:9], patch[:9]])


def installed_packages(root):
    """{name: version} of completely installed packages. pip writes INSTALLER after the files of a package."""
    found = {}
    for marker in (root / SITE).glob("*.dist-info/INSTALLER"):
        name, _, version = marker.parent.name[:-len(".dist-info")].rpartition("-")
        found[re.sub(r"[-_.]+", "-", name).lower()] = version
    return found


@dataclass
class Status:
    part: Part
    ok: bool
    note: str
    left: int                           # bytes still to download


def check_files(root):
    """Look at every needed part. Fast: compares names and sizes, reads no large file."""
    root, result, packages = Path(root), [], installed_packages(Path(root))
    for part in PARTS:
        missing, left, note = [n for n, v in part.packages.items() if packages.get(n) != v], part.size, ""
        if part.key == "packages":
            note = f"{len(part.packages) - len(missing)} of {len(part.packages)}"
            left = part.size * len(missing) // len(part.packages)
        if part.key == "python":
            ok = (root / PYTHON).is_file()
        elif part.key == "code":
            version = root / "code" / "VERSION"
            ok = version.is_file() and version.read_text() == code_version() and not missing
        elif part.packages:
            ok = not missing
        else:
            absent = [file for file in part.files if not file.present(root)]
            ok, left = not absent, sum(file.size for file in absent)
            note = f"{len(part.files) - len(absent)} of {len(part.files)} files" if len(part.files) > 1 else ""
        result.append(Status(part, ok, note, 0 if ok else left))
    return result


# --------------------------------------------------------------------------- hardware


@dataclass
class Hardware:
    gpu: str = ""
    index: int = 0
    vram: float = 0.0                   # GB
    vram_free: float = 0.0
    driver: str = ""
    cpu: str = ""
    ram: float = 0.0
    disk_free: float = 0.0
    problems: list = field(default_factory=list)


def _nvidia_smi():
    program = shutil.which("nvidia-smi")
    if not program and WINDOWS:
        for folder in (r"System32", r"..\Program Files\NVIDIA Corporation\NVSMI"):
            path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / folder / "nvidia-smi.exe"
            if path.is_file():
                program = str(path)
    if not program:
        return []
    query = [program, "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"]
    try:
        # stdin is given because a program without a console, like Blender, may not have a valid one to pass on
        text = subprocess.run(query, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20,
                              **NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == 5 and cells[2].isdigit():
            free = int(cells[3]) if cells[3].isdigit() else int(cells[2])
            gpus.append((int(cells[0]), cells[1], int(cells[2]) / 1024, free / 1024, cells[4]))
    return gpus


def _ram():
    if WINDOWS:
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extended")]
        memory = Memory(length=ctypes.sizeof(Memory))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
        return memory.total / GB
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB


def _cpu():
    if WINDOWS:
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def disk_free(root):
    """Free space on the drive of the engine folder, which may not exist yet."""
    path = Path(root)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free / GB
    except OSError:
        return 0.0


def detect_hardware(root):
    hw = Hardware(cpu=_cpu(), ram=_ram(), disk_free=disk_free(root))
    gpus = _nvidia_smi()
    if not WINDOWS:
        hw.problems.append("Only Windows is supported: the CUDA modules exist only for it")
    if not gpus:
        hw.problems.append("No NVIDIA graphics card found, or its driver is not installed")
        return hw
    hw.index, hw.gpu, hw.vram, hw.vram_free, hw.driver = max(gpus, key=lambda gpu: gpu[2])
    numbers = tuple(int(n) for n in re.findall(r"\d+", hw.driver)[:2])
    if WINDOWS and numbers < MIN_DRIVER:
        hw.problems.append(f"NVIDIA driver {hw.driver} is too old, install {MIN_DRIVER[0]} or newer")
    if hw.vram < 5.5:
        hw.problems.append(f"{hw.vram:.0f} GB of video memory is not enough, TRELLIS needs at least 6 GB")
    if hw.ram < 11:
        hw.problems.append(f"{hw.ram:.0f} GB of RAM is too little, 16 GB is recommended")
    return hw


def best_settings(hw, second=False):
    """
    The settings this PC can run. Video memory decides the precision and the resolution, the rest scales with the class
    of the card. Half precision is hardly a loss: five test objects came out as exact as in full precision, and as fast.
    TRELLIS.2 has measured peaks of 3 GB (resolution 512) and 5 to 7 GB (1024).
    """
    vram = hw.vram if hw else 0
    tier = "Light" if vram < 7.5 else "Balanced" if vram < 11 else "High"
    if second:
        settings = {"Light": dict(resolution=512, texture=2048, triangles=50_000),
                    "Balanced": dict(resolution=1024, texture=2048, triangles=100_000),
                    "High": dict(resolution=1024 if vram < 15 else 1536, texture=4096, triangles=200_000)}[tier]
        settings.update(steps=12, half=False)
    else:
        settings = {"Light": dict(half=True, steps=12, texture=1024, triangles=20_000),
                    "Balanced": dict(half=False, steps=25, texture=2048, triangles=30_000),
                    "High": dict(half=False, steps=25, texture=2048, triangles=50_000)}[tier]
        settings["resolution"] = 0
    # The loaded networks of TRELLIS take about 5 GB of RAM. With little RAM they are unloaded after each run.
    settings.update(tier=tier, keep_loaded=bool(hw and hw.ram > 23 and not second))
    settings.update(structure_guidance=7.5, detail_guidance=3.0)        # the values of the official demos
    return settings


# --------------------------------------------------------------------------- set-up


class Stopped(Exception):
    pass


class SetupError(Exception):
    pass


def child_environment(gpu_index=0):
    """A clean environment for the engine's Python: nothing from Blender's or the user's Python leaks in."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "PIP_", "CONDA"))}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu_index), PYTHONUTF8="1")
    return env


def engine_command(root, *arguments):
    return [str(root / PYTHON), "-s", "-X", "utf8", "-u", *map(str, arguments)]


class Setup:
    """
    Brings the engine folder into the state described by PARTS. Safe to stop and to start again: finished parts are
    skipped and large files continue where they stopped.

    log(text) and progress(fraction, text) are called from the thread that runs run() or test().
    """

    def __init__(self, root, log, progress, gpu_index=0):
        self.root, self.log, self.progress, self.gpu_index = Path(root), log, progress, gpu_index
        self.stopping, self.process = False, None
        self.total, self.done, self.shown = 1, 0, 0.0               # bytes, bytes, fraction on the progress bar

    def stop(self):
        self.stopping = True
        if self.process:
            self.process.kill()

    def run(self, keys):
        """Install the parts with these keys, as far as they are missing."""
        missing = [status for status in check_files(self.root) if not status.ok and status.part.key in keys]
        self.total = sum(status.part.size for status in missing) or 1
        # Weights stay as they are. The rest is there three times for a moment: packed, unpacked and larger than before.
        need = sum(status.left * (1 if status.part.files and status.part.files[0].path.startswith("models/") else 3)
                   for status in missing) / GB + 0.5
        free = disk_free(self.root)
        if free < need:
            raise SetupError(f"Not enough disk space: {need:.0f} GB needed, {free:.0f} GB free")
        if WINDOWS and len(str(self.root / SITE)) + LONGEST_PATH > 258:
            raise SetupError("The path of the engine folder is too long for Windows. Choose a shorter one, "
                             "like D:\\Trellis")
        (self.root / "downloads").mkdir(parents=True, exist_ok=True)
        for status in missing:
            self.part = part = status.part
            self.log(f"Getting {part.title}, {megabytes(status.left)}")
            start = self.done
            for file in part.files:
                if self.stopping:
                    raise Stopped
                if file.verifiable and file.present(self.root):
                    self.done += file.size
                else:
                    self.download(file)
            getattr(self, f"install_{part.key}", lambda part: None)(part)
            if not next(status for status in check_files(self.root) if status.part is part).ok:
                raise SetupError(f"{part.title} was not installed completely, see the log")
            self.done = start + part.size
        self.test()
        shutil.rmtree(self.root / "downloads", ignore_errors=True)

    def test(self):
        """Let the engine import every GPU module and run a tiny operation with each."""
        failed = []

        def on_line(line):
            if "FAILED: " in line:
                failed.append(line.split("FAILED: ")[1])

        self.log("Testing the engine")
        self.show(0, "Testing the engine")
        if self.execute(engine_command(self.root, HERE / "worker.py", "--home", self.root, "--check"), on_line):
            raise SetupError(f"The engine test failed: {failed[0] if failed else 'see the log'}")
        self.log("The engine works")

    def show(self, extra, text):
        self.shown = max(self.shown, min((self.done + extra) / self.total, 1.0))    # sizes are partly estimates
        self.progress(self.shown, text)

    # ---------------------------------------------------------------- download

    def download(self, file):
        """Try every address, continue partial files, give up after several attempts in a row without a single byte."""
        target = self.root / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        part, failures = target.with_name(target.name + ".part"), 0
        while True:
            before = part.stat().st_size if part.exists() else 0
            url = file.urls[failures % len(file.urls)]
            try:
                size = self.fetch(url, part, file)
                break
            except (OSError, http.client.HTTPException, EOFError) as error:
                gained = (part.stat().st_size if part.exists() else 0) > before
                failures = 1 if gained else failures + 1
                refused = isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404, 410)
                self.log(f"Connection problem: {error or type(error).__name__}")
                if failures > 7 or refused and failures >= len(file.urls):
                    raise SetupError(f"Could not download {target.name}: {error}. "
                                     f"Press Download again to continue from the same place")
                for _ in range(min(2 ** failures, 20) * 10):
                    if self.stopping:
                        raise Stopped
                    time.sleep(0.1)
        if file.sha256:
            self.show(size, f"Verifying {target.name}")
            digest = hashlib.sha256()
            with open(part, "rb") as stream:
                while block := stream.read(1 << 22):
                    if self.stopping:
                        raise Stopped
                    digest.update(block)
            if digest.hexdigest() != file.sha256:
                part.unlink()
                raise SetupError(f"{target.name} arrived damaged and was deleted. Press Download to get it again")
        os.replace(part, target)
        self.done += size

    def fetch(self, url, part, file):
        have = part.stat().st_size if part.exists() and file.verifiable else 0
        headers = {"User-Agent": "TrellisUI/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30)
        except urllib.error.HTTPError as error:
            if error.code == 416 and have:                          # nothing left to send: the file is complete
                return have
            raise
        with response:
            if have and response.status != 206:                     # the server cannot continue, start again
                have = 0
            length = response.headers.get("Content-Length")
            expected = have + int(length) if length else file.size
            started, received, shown = time.time(), have, 0.0
            with open(part, "ab" if have else "wb") as stream:
                while block := response.read(1 << 18):
                    if self.stopping:
                        raise Stopped
                    stream.write(block)
                    received += len(block)
                    if time.time() - shown > 0.3:
                        shown = time.time()
                        speed = (received - have) / max(shown - started, 0.1) / 1e6
                        of = f" of {expected / 1e6:,.0f}" if expected else ""
                        self.show(received, f"{self.part.title}: {received / 1e6:,.0f}{of} MB, {speed:.1f} MB/s")
        if expected and received < expected:
            raise EOFError(f"the connection was closed at {received / 1e6:,.0f} of {expected / 1e6:,.0f} MB")
        return received

    # ---------------------------------------------------------------- install

    def execute(self, command, on_line=None):
        """Run a program, send its output to the log, return its exit code."""
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                        env=child_environment(self.gpu_index), cwd=self.root, **NO_WINDOW)
        with self.process as process:
            for line in process.stdout:
                line = line.rstrip()
                if line and not (on_line and on_line(line)):
                    self.log(line)
        self.process = None
        if self.stopping:
            raise Stopped
        return process.returncode

    def pip(self, title, *arguments):
        finished = last = 0

        def on_line(line):
            """While pip downloads a package, it prints lines like 'Progress 123 of 456'."""
            nonlocal finished, last
            if not line.startswith("Progress "):
                return line.startswith(("Processing ", "Looking in", "Installing collected", "Successfully"))
            now = int(line.split()[1])
            if now < last:
                finished += last
            last = now
            self.show(finished + last, f"{title}: {(finished + last) / 1e6:.0f} MB")
            return True

        for folder in (self.root / SITE).glob("*.dist-info"):       # left by an interrupted installation
            if not (folder / "INSTALLER").is_file():
                shutil.rmtree(folder)
        self.show(0, title)
        if self.execute(engine_command(
                self.root, "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input", "install",
                "--no-deps", "--no-compile", "--no-warn-script-location", "--progress-bar", "raw",
                "--retries", "10", "--timeout", "30", *arguments), on_line):
            raise SetupError(f"{title} failed, see the log")

    def install_python(self, part):
        fresh = self.root / "runtime.new"
        shutil.rmtree(fresh, ignore_errors=True)
        with tarfile.open(self.root / part.files[0].path) as archive:
            archive.extractall(fresh, filter="data")
        self.replace_folder(fresh / "python", self.root / "runtime")
        shutil.rmtree(fresh, ignore_errors=True)

    @staticmethod
    def replace_folder(new, old):
        """Antivirus programs hold fresh files open for a moment, then Windows refuses to rename their folder."""
        shutil.rmtree(old, ignore_errors=True)
        for attempt in range(20):
            try:
                return os.replace(new, old)
            except PermissionError:
                time.sleep(1)
        raise SetupError(f"Windows does not allow to create {old}. Close programs that use this folder")

    def install_torch(self, part):
        wheels = [self.root / file.path for file in part.files]
        self.pip("Installing PyTorch, this takes a few minutes", "--no-index", *wheels)
        for wheel in wheels:
            wheel.unlink()

    def install_packages(self, part):
        self.pip("Installing packages", "-r", HERE / "requirements.txt")

    def install_code(self, part):
        """Unpack only the needed folders, put the low-VRAM mesh extraction in place, install the CUDA modules."""
        self.show(0, "Unpacking the TRELLIS code")
        fresh, downloads = self.root / "code.new", self.root / "downloads"
        shutil.rmtree(fresh, ignore_errors=True)
        wanted = {"trellis": ("trellis/", "api_spz/", "whl/", "LICENSE"), "dinov2": ("dinov2/",),
                  "utils3d": ("utils3d/",)}
        for name, folders in wanted.items():
            with zipfile.ZipFile(downloads / f"{name}.zip") as archive:
                for item in archive.infolist():
                    inner = item.filename.partition("/")[2]         # without the archive's top folder
                    if inner.startswith(folders) and not item.is_dir():
                        item.filename = inner
                        archive.extract(item, fresh)
        mesh = fresh / "trellis" / "representations" / "mesh"
        (mesh / "flexicubes").mkdir(exist_ok=True)
        for name in ("flexicubes.py", "tables.py"):
            shutil.copy(downloads / name, mesh / "flexicubes" / name)
        shutil.copy(HERE / "cube2mesh.py", mesh / "cube2mesh.py")
        wheels = [next((fresh / "whl").glob(f"{name.replace('-', '_')}-{version}-*.whl"))
                  for name, version in part.packages.items()]
        self.pip("Installing the CUDA modules", "--no-index", "--force-reinstall", *wheels)
        shutil.rmtree(fresh / "whl")
        (fresh / "VERSION").write_text(code_version())
        self.replace_folder(fresh, self.root / "code")
