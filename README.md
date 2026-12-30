# Trellis UI

A Blender add-on that turns **photos or a line of text into textured 3D models**, on your own graphics card. It is a front end for Microsoft's [TRELLIS](https://github.com/microsoft/TRELLIS) and [TRELLIS.2](https://github.com/microsoft/TRELLIS.2). One button installs everything they need: no Python, no command line, no account.

![Six models made with TRELLIS.2 from one picture each: a walking tank, a fishbowl, a motorbike, an hourglass, a palm and a pair of wings](images/examples.jpg)

*Each model was made with TRELLIS.2 from the single picture in its corner, on a laptop with an RTX 3070.*

- **Two models, one switch.** TRELLIS is fast and takes photos, a text or both. TRELLIS.2 builds a much finer shape with real materials: color, roughness, metal and glass.
- **TRELLIS.2 with 8 GB.** The original asks for 24 GB of video memory. Here it runs at resolution 1024 on a laptop with an RTX 3070 and 8 GB.
- **From photos.** One photo is enough. Up to eight photos of the same object leave less to invent.
- **From text.** Describe an object and get a model of it.
- **Text hint.** Add a line of text to the photos and say what they don't show. What they do show stays as it is.
- **Checked against your photos.** The add-on builds several rough shapes, goes on with the one whose outline fits your photos best, and tells you which photo doesn't fit.
- **Round shapes and soft fur.** TRELLIS.2 makes round things out of flat facets, and fur out of thousands of single hairs that tear apart in a finished model. The add-on rounds the facets and gives fur one closed surface.
- **Raw model for baking.** Keep the dense model next to the finished one, in the same place, ready for a normal map bake. With TRELLIS.2 it often has 5 to 15 million triangles.
- **Fits itself to your PC.** It looks at the graphics card and the memory and picks settings that work. All of them can be changed by hand.

**Version:** 1.4.0 · **Blender:** 5.2 and later · **System:** Windows 10 or 11, NVIDIA card with 6 GB or more · **License:** GPL-3.0-or-later, see [License](#license) for the parts it downloads

![Trellis UI in Blender: the panel with one picture, and the hourglass that TRELLIS.2 made of it in 6 minutes](images/in_blender.jpg)

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [From photos](#from-photos)
- [From text](#from-text)
- [Text hint](#text-hint)
- [TRELLIS or TRELLIS.2](#trellis-or-trellis2)
- [Round shapes and fur](#round-shapes-and-fur)
- [Settings](#settings)
- [Fewer mistakes, more quality](#fewer-mistakes-more-quality)
- [Files](#files)
- [How it works](#how-it-works)
- [What gets downloaded](#what-gets-downloaded)
- [If something goes wrong](#if-something-goes-wrong)
- [Verification](#verification)
- [Limitations](#limitations)
- [Changelog](#changelog)
- [License](#license)

---

## Requirements

- Blender 5.2 or later
- Windows 10 or 11, 64 bit. The CUDA modules of TRELLIS exist ready-made only for Windows here, so there is no Linux or macOS version.
- An NVIDIA card with at least 6 GB of video memory and a driver from version 528.33 on
- 16 GB of RAM
- Free disk space for the parts you use:

| | Video memory | Download | On disk |
|---|---|---|---|
| TRELLIS, photos | 6 GB | 8.0 GB | 12 GB |
| Text prompts and text hints, in addition | 6 GB | 4.4 GB | 4.4 GB |
| TRELLIS.2 at 512 | 6 GB | 15 GB | 19 GB |
| TRELLIS.2 at 1024 and 1536 | 8 GB | 17.5 GB | 21 GB |

Both models share 4 GB of downloads, so TRELLIS and TRELLIS.2 at 1024 together are 21.4 GB. The add-on downloads only what the chosen model needs and asks before every download.

## Installation

1. Download the zip from the [latest release](https://github.com/IuriiKruglov/TrellisUI/releases/latest). Don't unpack it.
2. In Blender, open **Edit > Preferences > Get Extensions**, click the arrow at the top right, choose **Install from Disk…** and pick the zip.
3. In the 3D View, press **N** and open the tab **Trellis**.
4. Click **Download**. If Blender is set to work offline, the box offers **Allow Online Access** first. A stopped download goes on where it was.

![The panel before the first download, for TRELLIS and for TRELLIS.2](images/setup.png)

The parts go into the folder `TrellisEngine` in your user folder. **Setup** in the panel shows it and lets you choose another one, for example on a larger disk. Nothing is installed into Windows or into Blender's own Python.

**Updating:** install the new zip the same way. The engine folder stays, only new parts are downloaded.

**Removing:** remove the add-on under **Get Extensions**, then delete the engine folder.

## From photos

1. Keep **Photos** selected and open an image in the field below the model switch.
2. Optional: **Add Photos** adds up to seven more photos of the same object.
3. Click **Generate**. The progress bar shows the step, the log below it shows more.

The finished model stands on the 3D cursor, with its texture packed into the .blend file. Blender stays usable meanwhile.

![The panel with four photos of a Santa figure, and the finished model in the 3D View](images/photos.png)

**Good photos** show one object, completely, from slightly above, with even light. The background is removed automatically. A PNG with transparency is used as it is, which helps with thin or bright parts that the automatic cut-out loses.

**Several photos** should show the same object in the same pose. The first one leads: it decides what the object looks like, the others fill in the rest. After the run the panel names photos that don't fit the main one, usually because an arm, a door or a rotor stands differently there. A photo that contradicts the main one is left out by itself, see [How it works](#how-it-works).

## From text

Select **Text** and describe one object in English: what it is, its material, color and style. The first 60 words or so count. Text always uses TRELLIS, because there is no text version of TRELLIS.2.

![Four models made from a line of text each](images/text_to_model.png)

Text gives simpler models than photos. If you have any picture of the thing, use the picture.

## Text hint

A photo says nothing about the back. The field **Text hint** below the photos is the place for what you know about it, for example "a farmer with a large backpack on his back".

The photos still lead. The add-on finds out from where every photo was taken, and the hint gets its full strength only in the places that no photo can see. What the photos show stays as it is.

![A farmer from one picture with TRELLIS: his back without a hint, his back with the hint "a farmer with a large backpack on his back", and the unchanged front](images/text_hint.jpg)

- Describe the whole object with the detail you want, not only the detail.
- Say what is there. "No", "without", "left" and "right" are rarely understood.
- A hint is a push, not an order. Backpack and wings worked at once, a sidecar for a motorbike photographed from the side never came. If a hint is ignored, raise **Hint Strength** in the settings.
- TRELLIS uses the hint for shape, details and colors. TRELLIS.2 has no text model of its own and takes only the rough shape from it. The details then come from the photo: there, the farmer's backpack became a leather bag full of vegetables.
- The hint needs the text model of TRELLIS, 4.4 GB. The panel offers it as soon as you type one.

## TRELLIS or TRELLIS.2

![The same picture as a model from TRELLIS and from TRELLIS.2](images/trellis_or_trellis2.jpg)

| | TRELLIS | TRELLIS.2 |
|---|---|---|
| Good for | quick drafts, text, many variants | the final model, hard surfaces, thin parts, glass |
| Takes | photos, text, both | photos, with a text hint |
| Raw model | about 400,000 triangles | 1 to 2 million triangles at 512, 5 to 15 million at 1024, in extreme cases more |
| Materials | color | color, roughness, metal, opacity |
| Time on a laptop RTX 3070 | 70 to 80 seconds | 1 minute at 512, 2.5 to 8 minutes at 1024, 6 minutes and more at 1536 |
| Video memory, peak | 3 to 4 GB | 3 GB at 512, 3.5 to 7 GB at 1024 |

**Glass, water and the like** get a material of their own with opacity, so that a game engine draws only them as transparent. What lies behind the glass is kept: the sand in an hourglass, the fish in a bowl, the seats behind a canopy if the model has any.

**Resolution** is the number of voxels along the longest edge. Very large and complex objects are computed at a slightly lower one, exactly as in the original. The log says so.

## Round shapes and fur

TRELLIS.2 builds round things the way a low-poly model does: a cushion, a nose or a fender is made of flat facets, and more triangles only copy the facets more exactly. Fur becomes thousands of single hairs, which tear into shards and holes when the triangles are reduced. The two buttons behind **Smooth** in the settings take care of that. Both are on from the start.

![Before and after: sofa cushions made of flat facets become round, and a torn beard becomes one soft surface](images/smooth.jpg)

- **Facets** makes round shapes round. Hard edges, seams, rivets and other details stay as they are. No point moves by more than two voxels, at resolution 1024 that is a five-hundredth of the longest edge. The raw model is rounded too, so a normal map baked from it stays smooth.
- **Fur** gives fur one soft, closed surface without holes and single hairs. You still see the hairs in the color, and the raw model keeps every one of them for baking. Feathers, leaves and wires are left alone.

Switch a button off if you want exactly what TRELLIS.2 made, for example the facets for a low-poly look.

## Settings

![All settings of TRELLIS and of TRELLIS.2](images/settings.png)

**Best Settings for This PC** is on at first. It chooses by the video memory:

| Video memory | TRELLIS | TRELLIS.2 |
|---|---|---|
| below 7.5 GB | half precision, 12 steps, 1024 px, 20,000 triangles | 512, 2048 px, 50,000 triangles |
| 8 to 10 GB | full precision, 25 steps, 2048 px, 30,000 triangles | 1024, 2048 px, 100,000 triangles |
| 11 GB and more | full precision, 25 steps, 2048 px, 50,000 triangles | 1024, from 16 GB on 1536, 4096 px, 200,000 triangles |

Switch it off to set everything by hand. The values of the preset stay as a starting point.

| Setting | What it does |
|---|---|
| Photos | **All at Once** uses every photo in every step. **In Turns** uses one photo per step, as fast as a single photo |
| Resolution | TRELLIS.2 only: 512, 1024 or 1536 |
| Precision | TRELLIS only. **Half** needs less memory, the models are practically the same |
| Steps | Sampling steps. See the next section for what more steps bring |
| Shape Fit, Detail Fit | How closely shape and details follow the photo. The defaults are those of the original |
| Texture | 512 to 4096 pixels |
| Triangles | 500 to 1,000,000 for the finished model |
| Keep Loaded | TRELLIS only. The next run starts at once, about 5 GB of RAM stay occupied |
| Seed | Another number gives another variant. The arrows button takes a new one for every run |
| Shape Tries | How many rough shapes are built before the one that fits your photos best is chosen. Not with text alone, there is nothing to compare with |
| Smooth | TRELLIS.2 only. **Facets** rounds shapes that are made of flat facets, **Fur** gives fur one soft surface, see [Round shapes and fur](#round-shapes-and-fur) |
| Size | Longest edge of the model in the scene |
| Keep Raw Model | Also keeps the dense model, see [Files](#files) |

## Fewer mistakes, more quality

All these models invent what the photos don't show. What helps, the most effective first:

1. **TRELLIS.2** for the final model. No setting of TRELLIS comes close to it.
2. **Show more.** A photo from the back is worth more than any setting.
3. **Say more.** Use the text hint for what no photo shows.
4. **Another seed**, if one part stays wrong.
5. **Shape Tries.** 3 to 5 tries sort out shapes that don't fit your photos. One try costs 11 seconds with TRELLIS and 16 seconds with TRELLIS.2.

**More steps don't help.** This and the list above were measured with ten objects whose true shape is known. The error is the mean distance between the rough shape and the true surface, in voxels of 1/64 of the object:

| | TRELLIS | TRELLIS.2 |
|---|---|---|
| One photo | 1.51 | 1.21 |
| Four photos | 1.30, four of the objects, with one photo they had 1.71 | 0.98 |
| Best of five tries | 1.45 | |
| 12, 25, 50 and 100 steps | 1.50, 1.45, 1.47 and 1.53, the differences are chance | |

With TRELLIS.2, 30 steps instead of 12 gave another variant, not a better one. More **triangles** do help fine things like leaves, spokes and chains, and a **4096 px** texture holds all the detail of the resolutions 1024 and 1536.

For a baked asset, switch **Keep Raw Model** on, set **Triangles** to your budget and bake the normals from the raw model. Both objects have the same place and size.

## Files

Every run leaves these files in `TrellisEngine\outputs`. **Open Models Folder** at the bottom of the panel opens it.

| File | Content |
|---|---|
| `name.glb` | The finished model with textures, for any program. Glass is a second object in it |
| `name.png` | Color, with TRELLIS.2 and glass also opacity |
| `name_material.png` | TRELLIS.2: roughness in the green channel, metal in the blue one, as in glTF |
| `name_raw.glb` | The raw model, if wanted. From TRELLIS.2 with a color for every vertex |
| `name_input.png` | What the model really saw: your photos, cut out |

The log goes to `TrellisEngine\logs\trellis.log`. **Copy** and **Open File** in the panel help when you want to report a problem.

## How it works

The add-on itself is small and runs inside Blender. The models need Python 3.11, PyTorch and CUDA modules, so they live in the engine folder and work in a process of their own. That process ends with Blender.

A run has these steps: cut the object out of the photos, let a vision model read them, build the rough shape in a cube of 64 voxels per edge, refine it, turn it into a mesh, reduce and unwrap that, and make the texture.

Some things differ from the original code:

- **Several photos.** The models were trained with one photo and guess its viewpoint by themselves. With several photos they sometimes guess that the object was turned by 180 degrees, and then a figure gets arms on both sides. So in every step each photo counts only as far as it pulls in the same direction as the main photo.
- **Choosing the rough shape.** The outline of every rough shape is compared with the outlines in your photos from all sides. That takes a fraction of a second, so several tries are cheap.
- **Text hint.** Photo model and text model of TRELLIS work on the same rough shape. The difference between "with this text" and "without a text" is added to what the photo model says. Added everywhere, it also grew things in front of the object, where the photo clearly shows nothing. So in every step the add-on looks for the camera of every photo, finds the part of the shape that is hidden from it, and lets the text count fully only there.
- **TRELLIS.2 with 8 GB.** The networks are the original ones, with the same numbers. They come one after the other from the disk into the video memory, and the sparse layers are written in plain PyTorch, in portions.
- **The surface of TRELLIS.2.** Its raw surface has gaps and, in fur and hair, thousands of hidden inner walls. The original wraps a second skin around everything, on both sides of every wall. Here the add-on finds out how much daylight reaches every point, from 128 directions, and puts the surface between light and dark. That gives one layer that looks outwards everywhere, without anything that nobody can see.
- **Facets.** The kinks between the facets of a round shape all bend the same way. Wrinkles, seams and rivets bend to and fro, and hard edges bend much more. The add-on measures that around every point, smooths the direction of the surface as far as it allows, and then moves the points until they fit.
- **Fur.** Fur bends very tightly everywhere, and it grows on a body. The second part tells it from leaves, stems and wires. In fur, the add-on looks for holes from 64 directions and fills them up to their rim, like water in a hollow. Gaps between two things, like a beard and a coat, are open at one end, so they stay. Then everything that a small ball doesn't fit into is filled, and the rest is smoothed to one surface before the triangles are reduced.

## What gets downloaded

| Part | Size | From |
|---|---|---|
| Python 3.11 | 26 MB | [python-build-standalone](https://github.com/astral-sh/python-build-standalone) |
| PyTorch 2.7 with CUDA 12.8, xformers | 3.4 GB | pytorch.org |
| Packages | 204 MB | PyPI |
| TRELLIS code and CUDA modules | 82 MB | GitHub |
| TRELLIS model | 2.8 GB | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) |
| DINOv2, reads the photos for TRELLIS | 1.2 GB | Meta |
| IS-Net, removes the background | 179 MB | [rembg](https://github.com/danielgatis/rembg) |
| Text model with CLIP | 4.4 GB | [microsoft/TRELLIS-text-xlarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge), OpenAI |
| TRELLIS.2 model with DINOv3 | 8.4 GB | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), Meta |
| TRELLIS.2 at 512 | 2.6 GB | microsoft/TRELLIS.2-4B |
| TRELLIS.2 at 1024 and 1536 | 5.2 GB | microsoft/TRELLIS.2-4B |

Everything comes from a fixed version. Python, PyTorch and all models are also compared with a known SHA-256 checksum. After that the add-on works offline. It sends nothing: photos and models stay on your PC.

## If something goes wrong

| Message or problem | What to do |
|---|---|
| "Not enough video memory" | Close other programs that use the graphics card. For TRELLIS choose half precision, for TRELLIS.2 a lower resolution |
| "PyTorch does not see the NVIDIA GPU" | Update the NVIDIA driver and restart the PC |
| "TRELLIS found no object" | Use a photo with a clearer background, or a PNG with transparency |
| Parts of the object are missing | Look at `name_input.png`. If the cut-out lost them, cut the object out yourself |
| A download fails | Click **Download** again, it goes on from the same place |
| Something in the engine seems broken | **Setup > Test Engine** tries every module and names the one that fails |

If that doesn't help, open an [issue](https://github.com/IuriiKruglov/TrellisUI/issues) with the text of the log. **Copy** puts it on the clipboard.

## Verification

Everything in this README was measured on one laptop: RTX 3070 with 8 GB, Ryzen 9 5900HX, 16 GB of RAM, Windows 11, Blender 5.2.2. Other cards were not tested, and I'd be glad to hear how it runs on them.

| Source | Model | Time | Video memory, peak | Raw model | Finished |
|---|---|---|---|---|---|
| Santa, four photos, two tries | TRELLIS | 2:18 | 2.6 GB | 0.4 million | 30,000 |
| Rowing boat, from text | TRELLIS | 1:25 | 2.4 GB | 0.2 million | 29,998 |
| Santa, one photo | TRELLIS.2, 512 | 1:06 | 2.9 GB | 1.2 million | 49,840 |
| Santa, one photo | TRELLIS.2, 1024 | 2:45 | 3.8 GB | 5.5 million | 99,649 |
| Santa, four photos | TRELLIS.2, 1024 | 5:10 | 3.3 GB | 4.5 million | 99,549 |
| Santa, one photo | TRELLIS.2, 1536 | 6:43 | 5.3 GB | 12.9 million | 99,169 |
| Hourglass, two tries | TRELLIS.2, 1024 | 5:59 | 5.2 GB | 9.6 million | 94,698 |
| Walking tank | TRELLIS.2, 1024 | 7:39 | 6.8 GB | 14.5 million | 96,569 |
| Fishbowl | TRELLIS.2, 1024 | 19:00 | 12 GB, a third of it in the RAM | 23.6 million | 85,586 |

- The networks of TRELLIS.2 are written anew here. With the same input and the same random weights, every one of them gives exactly the same numbers as Microsoft's code.
- TRELLIS.2 was run completely with nvdiffrast, diff-gaussian-rasterization and kaolin blocked.
- Panels, downloads, error messages, both models and the way of the result into the scene are covered by automatic tests in Blender 5.2 and 5.3.

## Limitations

- Windows and NVIDIA only.
- One object per run. Scenes, rooms and landscapes don't work.
- What no photo shows is invented. Text on signs and small lettering rarely comes out readable.
- The models are not made for exact dimensions. For engineering parts, use them as a reference to model on.
- TRELLIS bakes the light of the photo into the color. TRELLIS.2 separates them better, not perfectly.
- The topology is a dense triangle mesh. For a deforming character, retopologize it.
- Fur is recognized by its shape. If something else is taken for fur, fine gravel for example, switch **Fur** off for that model.
- With TRELLIS.2 every further photo adds to the time. Four photos take about twice as long as one.

## Changelog

| Version | Changes |
|---|---|
| **1.4.0** | **Round shapes:** what TRELLIS.2 builds out of flat facets is round now, hard edges and details stay. **Soft fur:** fur gets one closed surface instead of thousands of hairs that left holes in the finished model. Two buttons switch both on and off |
| **1.3.0** | **TRELLIS.2** with a switch in the panel, from 6 GB of video memory on: resolution 512, 1024 and 1536, color, roughness, metal and glass. **Models from text.** **Text hint** for what the photos don't show. Several photos no longer give a figure arms on both sides, because each photo counts only as far as it agrees with the main one. Finer cut-out from the full photo. Sharp edges stay sharp. Unwrapping dense models is 4 to 6 times faster. Up to 500 steps and 1,000,000 triangles. First public release |
| **1.2.0** | Full precision, several rough shapes with a check against the photos, raw model, cleaning without holes |
| **1.1.0** | Several photos |
| **1.0.0** | First version |

## License

The add-on: **GPL-3.0-or-later**, see [LICENSE](https://github.com/IuriiKruglov/TrellisUI/blob/main/LICENSE).

It downloads models and modules with licenses of their own. Please check them for your purpose, this overview is no legal advice:

| Part | License | Used by |
|---|---|---|
| TRELLIS and TRELLIS.2, code and models | MIT | |
| DINOv2 | Apache-2.0 | TRELLIS |
| DINOv3 | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) by Meta, not for military, weapons, nuclear and espionage purposes | TRELLIS.2 |
| CLIP | MIT | text |
| [IS-Net](https://github.com/xuebinqin/DIS) | Apache-2.0 for the code, nothing is stated for the model itself | removing the background, not for pictures with transparency |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | NVIDIA Source Code License, **non-commercial** | TRELLIS only |
| [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) | Gaussian-Splatting License, **non-commercial** | TRELLIS only |

The last two make the texture of TRELLIS. **TRELLIS.2 works without them**, the add-on brings its own code for these steps. That matters if you want to use the models in a commercial game.

Built with DINOv3. The pictures of the walking tank, fishbowl, motorbike, hourglass, palm, wings and farmer that the examples were made from are example images of [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2).

Made by Iurii Kruglov and Claude (Anthropic).

Blender is a registered trademark of the Blender Foundation. This project is not affiliated with or endorsed by the Blender Foundation, Microsoft or Meta.
