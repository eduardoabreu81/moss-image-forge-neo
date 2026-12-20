<p align="center">
  <img src=".github/banner.jpg" alt="MOSS-Image for Forge Neo banner"/>
</p>

# 🖼️ MOSS-Image for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.4.2-brightgreen)](https://github.com/eduardoabreu81/moss-image-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate with **[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)** inside Forge Neo, using the checkpoint, preset and Generate button you already know - text-to-image with sharp text in English and Chinese, image-to-image, and layouts placed with boxes in the prompt.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) or **reForge**. On an older version it stays disabled and tells you so in the console - the WebUI itself keeps working as usual. On reForge it adds what reForge's own MOSS-Image lacks: see [reForge](#-reforge).

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.4.2 - Clear Message for the Wrong VAE

- **The wrong VAE is named** - a VAE that is not the FLUX.2 autoencoder (FLUX.1's `ae`, or a Qwen-Image / Wan one such as Anima's) no longer stops the generation with `KeyError: 'decoder.conv_in.weight'`: MOSS-Image now says the selected VAE is another one and asks for `flux2-vae.safetensors` under **VAE / Text Encoder**

### v0.4.1 - Off reForge's Verified List

- **Off reForge's list of verified scripts** - the extension no longer adds itself to it, so reForge decides which scripts it has verified. reForge's notice about scripts not verified with a model family may name this extension again

### v0.4.0 - Runs On reForge

- **Works on reForge** - on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Gradio 6), which runs MOSS-Image itself, the extension adds what reForge lacks: the **MOSS** schedule type (upstream's exact grid, which the 4-step LoRA was trained on), layout prompts kept whole with sd-dynamic-prompts and with `#` colors, and [LoRAs per box](https://github.com/eduardoabreu81/moss-image-forge-neo#-loras-per-box), with their settings under **Settings → MOSS-Image**
- **A layout's `#` colors survive a LoRA tag in the prompt** - with a `<lora:...>` on a line of its own, a layout with palette colors reached the model cut at the first `#`; it now reaches it whole, on Forge Neo too
- A `#` comment still runs to the end of its line: put LoRA tags before the layout or on a line of their own
- Forge Neo works as before (same pictures, pixel for pixel, in our checks)

Full version history: [Changelog](https://github.com/eduardoabreu81/moss-image-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🖼️ Native Generation

<p align="center"><img src=".github/images/text-rendering.jpg" alt="A refrigerator with a sticky note in Chinese, and another one with a note that reads Moss works on Forge Neo" width="720"></p>

- Runs inside txt2img and img2img - no separate tab, no extra environment
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- Uses the same autoencoder as FLUX.2 and FLUX 3 - if you have `flux2-vae`, you already have it
- Writes the text you put in quotes in the prompt, in English and in Chinese
- About a minute per 1024x1024 image at 50 steps on an A40 with the INT8 files

### 📝 Text and Posters

<p align="center"><img src=".github/images/poster-and-guidance.jpg" alt="A travel poster titled PORTO AZUL with Summer Festival 2026 at the bottom, and the refrigerator made with plain CFG" width="720"></p>

- Titles, captions and signs come out as written - put the exact words in quotes
- Any size that is a multiple of 16, such as 832x1248 for a poster

### 📐 Layout by Boxes

<p align="center"><img src=".github/images/layout.jpg" alt="A vase, a chalkboard that reads MOSS LAYOUT and a teapot placed left to right by boxes, with the Base and the SFT model" width="720"></p>

- Tell the model where each thing goes: write the whole prompt as a JSON layout, in the format of [MOSS-Image's user guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental)
- A `summary.caption` for the whole scene, then one item per thing with its `caption`, its `text` if it is writing, and its `bbox`
- Boxes are `[top, left, bottom, right]` in pixels from the center of the picture - on a 1024x1024 image both axes go from -512 to 512
- Works with the Base and the SFT model; give boxes that make sense in the scene - things placed where they could not stand tend to follow the caption instead
- Rather draw than type? [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) writes the layout from boxes drawn with the mouse
- Works with sd-dynamic-prompts on: the infotext shows the layout without its `{ }`, but the model gets it whole

### 🎯 LoRAs per Box

<p align="center"><img src=".github/images/regional_lora.jpg" alt="Two young women in jeans and t-shirts, same seed, with their faces enlarged below: with no LoRA; with a hips slider and an age slider after the layout, where both women grow old and wide-hipped; and with the hips slider in the left woman's box and the age slider in the right woman's, in one pass and one pass per LoRA, where only the left one gets wider hips and only the right one grows old" width="900"></p>
<p align="center"><sub>Hips slider at 3 in the left box, age slider at 3 in the right box - SFT with its 8-step DMD</sub></p>

- Put a `<lora:...>` tag in an item's `caption` and that LoRA works only inside the item's `bbox` and on the item's own words; tags in `summary.caption` or after the layout still act on the whole picture
- `{"label":"character","caption":"a red fox sitting <lora:my_style:1>","bbox":[-300,-480,400,-40]}` - the LoRA's trigger words can go in the same caption
- Different LoRAs in different boxes work together; the same LoRA in two boxes covers both
- The infotext says which LoRA stayed in which box, for example *MOSS regional LoRA: my_style: box 1*
- Works with **[MOSS-Image] Backend** set either way, and with sd-dynamic-prompts on
- The edges of a box are softened, so the picture stays one picture: some light or color of a LoRA can reach a little past its box
- Plain LoRAs only: LoKr, LoHa, DoRA and the like keep acting on the whole picture, and the console says so. Off with MOSS Image Edit's reference pictures on Forge's built-in backend, and in ADetailer's crops
- **[MOSS-Image] How a LoRA is kept in its box** has two ways:
  - *One pass per LoRA* (the default): at every step the model runs once without the LoRAs and once more for each LoRA, with that LoRA on the whole picture, and each result is taken inside its own boxes. Each box gets its LoRA at full strength, and nothing of it reaches the other boxes - styles included: a flat anime LoRA at 2 in one woman's box made her anime while the other woman and the park stayed a photo. In the picture above the hips widened 107 px against 8 px for the other woman. Slower: about 58 s per picture with one LoRA and 74 s with two, against 42 s, at 1024x1024 in 8 steps
  - *In one pass*: as fast as the LoRAs on the whole picture, with the LoRA taken away outside its box inside the model. It keeps the other boxes as they are, but a LoRA comes out weaker in its own box (the hips above: 47 px), and a style LoRA at a high weight spreads over the whole picture
- **[MOSS-Image] Words a LoRA kept in its box acts on** applies to *In one pass*: *The box's own words* (the default) keeps the rest of the picture closest to how it is without the LoRA; *The whole prompt* gives the box more of the LoRA, and lets more of it reach the rest of the picture
- Turn it off under **Settings → Stable Diffusion → MOSS-Image → [MOSS-Image] Keep a LoRA tagged inside a layout box in that box**

### 🔁 Image-to-Image

<p align="center"><img src=".github/images/img2img.jpg" alt="The refrigerator with a Moss works on Forge Neo note, and the same picture redone in img2img with a note that reads Img2img works too" width="720"></p>

- Put a picture in img2img and describe the result: with **Denoising strength** around 0.6 the scene stays and the details you change follow the prompt

### ✏️ Image Editing

- The [MOSS Image Edit](https://huggingface.co/chinoll/Moss-Image-Edit) LoRA by chinoll changes what you ask and keeps the rest of the picture: colors, clothes, lighting, seasons, style
- Download `adapter_model.safetensors`, rename it to something clearer such as `moss_image_edit.safetensors` and put it in `models/Lora`
- Turn on **Settings → Stable Diffusion → MOSS-Image → [MOSS-Image] Enable Reference** - pinning it to **Quicksettings** helps if you switch often
- In img2img, put the picture in, set **Denoising strength** to 1, and write the change as the prompt with the LoRA, for example `<lora:moss_image_edit:1>Change only the pink dress to bright red. Keep the character, face, hair, pose, background and composition unchanged.`
- Tested with Euler, MOSS, 30 steps, CFG 4, 1024x1024, the authors' settings
- The picture goes to the model scaled down to 512 on its long side, the default of the LoRA authors' ComfyUI node; change it under **Settings → Stable Diffusion → MOSS-Image → [MOSS-Image] Reference Maximum Side Length** - 0 means no limit: the picture goes in at the job's Width x Height
- Works with the [8-step LoRA](#-8-step-lora) too: add both LoRAs to the prompt and use 8 steps, CFG 1 - about a minute per 1024x1024 picture
- The LoRA was trained mostly on illustrations: on photos the change is made, but the rest of the scene is kept more loosely - the framing, the background or the object's shape can change
- More pictures can go in through **ImageStitch Integrated** (up to 4 in all), but in our test with two the result turned into a collage, and it took about ten times longer - one picture is what works today
- Turn the setting off for plain img2img - with it on, the img2img picture is a reference, not a starting point

### 🎎 Anime to Real

<p align="center"><img src=".github/images/anime2real.jpg" alt="An anime girl with a silver braid in a school blazer, and the same girl, pose, outfit and classroom as a photo" width="720"></p>

- The [CROWN Anime2Real](https://huggingface.co/S3ckn11g0r/CROWN-MOSS-Image-Edit-Anime2Real-1to1) LoRA by NineCrowns redraws an anime picture as a photo, keeping the hair, outfit, pose and background
- Put `CROWN_MOSS_Image_Edit_Anime2Real_1to1_V1_r64.safetensors` in `models/Lora`, turn on **[MOSS-Image] Enable Reference** and use img2img with **Denoising strength** at 1, as in [Image Editing](#%EF%B8%8F-image-editing)
- Prompt: `<lora:moss_8step:1><lora:CROWN_MOSS_Image_Edit_Anime2Real_1to1_V1_r64:0.95> crown_anime2real, A2R, Convert this anime illustration into a photorealistic photo of a real person. Keep the same pose, hairstyle, expression, outfit and background.`
- With the [8-step LoRA](#-8-step-lora): 8 steps, CFG 1, about 45 seconds per 1024x1024 picture
- With **Reference Maximum Side Length** at 512 (the default) the person can come out a little smaller in the frame; at 768 the framing follows the picture more closely, but it is much slower
- MOSS Image Edit by chinoll is not needed for this one; on the same picture it did worse

### 🪶 Smaller Text Encoders

<p align="center"><img src=".github/images/smaller_encoders.jpg" alt="The same glassblower and travel poster made with the 9B text encoder and with the 4B, 2B and 0.8B ones and their adapters" width="720"></p>

- *Experimental.* A smaller Qwen3.5 reads the prompt, and a small adapter by [bakapotatolord](https://github.com/bakapotatolord/moss-image-smaller-encoder) turns what it reads into what MOSS-Image expects from the 9B. The checkpoint, the VAE, the prompt and the LoRAs stay the same
- Put the text encoder and **its own adapter** in `models/text_encoder`, restart Forge Neo, and select both under **VAE / Text Encoder** together with `flux2-vae` (in place of the 9B):

| Size | Text encoder | Adapter |
| :--- | :--- | :--- |
| 4B - recommended | [Qwen3.5-4B_int8_convrot](https://huggingface.co/beycanai/Qwen-LM/blob/main/Qwen3.5-4B_int8_convrot.safetensors) (4.8 GB) | [moss_qwen35_4b_to_9b_1600_train](https://github.com/bakapotatolord/moss-image-smaller-encoder/releases/download/adapter-1600-train/moss_qwen35_4b_to_9b_1600_train.safetensors) |
| 2B | [qwen3.5_2b_bf16](https://huggingface.co/Comfy-Org/Qwen3.5/blob/main/text_encoders/qwen3.5_2b_bf16.safetensors) (4.5 GB) | [moss_qwen35_2b_to_9b_1600_train](https://github.com/bakapotatolord/moss-image-smaller-encoder/releases/download/adapter-1600-train/moss_qwen35_2b_to_9b_1600_train.safetensors) |
| 0.8B - the smallest | [qwen3.5_0.8b_int8_convrot](https://huggingface.co/PotatoForge/qwen3.5-0.8b-int8-convrot/blob/main/qwen3.5_0.8b_int8_convrot.safetensors) (1.2 GB) | [moss_qwen35_08b_to_9b_1600_train](https://github.com/bakapotatolord/moss-image-smaller-encoder/releases/download/adapter-1600-train/moss_qwen35_08b_to_9b_1600_train.safetensors) |

- Other Qwen3.5 files of the same size work too, INT8 or BF16 (we tested the 4B with another INT8 ConvRot build of the same model); the adapter must match the size
- The 4B stays closest to the 9B. Simple scenes come out well with all three; text and prompts with several people drift more as the size goes down - in our poster test only the 9B spelled the title right, and the 0.8B added words of its own. All four test prompts, side by side, are in the [wiki](https://github.com/eduardoabreu81/moss-image-forge-neo/wiki/Smaller-Text-Encoders)
- With the [8-step LoRA](#-8-step-lora) at 832x1216, a picture took about the same time with each size (37-40 seconds): the gain is the smaller download and memory, not speed
- If an adapter is missing or made for another size, Forge Neo says which file to select
- It works when **[MOSS-Image] Backend** is set to Extension (the default); Forge's built-in MOSS-Image takes only the 9B

### 🧭 Upstream's Guidance

- The negative-prompt pass of CFG leaves out block 22 of the model, as the official pipeline does by default
- Change it under **Settings → Stable Diffusion → MOSS-Image → [MOSS-Image] Blocks skipped in the negative-prompt pass**: other blocks, comma-separated, or empty for plain CFG
- OpenMOSS says blocks 22, 24 and 26 all help the picture, so `22, 24, 26` is worth a try
- Plain CFG looks more realistic, but some details can fall apart
- Forge Neo 2.31 also has **[Moss-Image] Skip Layer Guidance** settings: they apply when **[MOSS-Image] Backend** is set to Forge built-in, and do nothing while the extension runs the checkpoint
- Newer Forge Neo builds also have **[Moss-Image] Reference Method** for editing: the same split applies - it works with Forge built-in, while **[MOSS-Image] Enable Reference** and **Reference Maximum Side Length** work with the extension

### ⚡ 8-Step LoRA

- The 8-step LoRA from [lodestones](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) works with the SFT model: pictures in 8 steps instead of 50, with no negative prompt pass
- Download `lora.safetensors`, rename it to something clearer such as `moss_8step.safetensors`, put it in `models/Lora` and add it to the prompt, for example `<lora:moss_8step:1>` - or use the LoRA tab as usual
- Set **Sampler** to Euler, **Schedule type** to MOSS (or Simple), **Steps** to 8 and **CFG** to 1
- It is a work in progress: the picture is sharp and the writing is readable, but fine details and text are a little less clean than with 50 steps. With 4 steps the picture came out washed out, so stay at 8
- If you prefer `lora_latest.safetensors`, the author recommends strength 0.7

### 🚀 4-Step LoRA

- The 4-step LoRA from [lvladikov](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) works with the SFT model: pictures in 4 steps instead of 50, with no negative prompt pass - use it instead of the 8-step one, not together
- Which file to download, into `models/Lora`:
  - INT8 checkpoint: `moss_sft_4step_rank_64_lora.safetensors`
  - BF16 checkpoint: `moss_sft_4step_rank_64_lora_comfyui.safetensors` - Forge Neo rounds away a small part of the LoRA on BF16 weights, and this file makes up for it
- Add it to the prompt at strength 1, for example `<lora:moss_sft_4step_rank_64_lora:1>` - or use the LoRA tab as usual
- Set **Sampler** to Euler, **Schedule type** to MOSS, **Steps** to 4 and **CFG** to 1. The MOSS schedule lands on the exact noise levels the LoRA was trained on
- Want more detail? The same LoRA also works at 8 steps, a little slower
- In our test the pictures came out sharp and the Chinese and English text was right and clean - clearly sharper than [akhaliq's 4-step LoRA](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps), which still works the same way if you already have it

### 🪶 INT4 Checkpoints

- The small INT4 ConvRot checkpoints shared by the community (about 3 GB, made for 8 GB cards) give a cleaner picture with **[INT4 W4A8 for Forge Neo](https://github.com/eduardoabreu81/forge-neo-int4-w4a8)**: same file, same memory, more precision
- It works with both choices of **[MOSS-Image] Backend**, and with other models that ship INT4 ConvRot files, such as Krea 2
- An INT4 file still loses some detail next to an INT8 one: if your card has room, the INT8 file of the same model gives the best picture

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Tells you which file is missing or wrong under **VAE / Text Encoder** (no autoencoder, or one that is not FLUX.2's, such as Anima's) instead of failing with a generic error
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads MOSS-Image itself on ComfyUI's code, with LoRAs, Skip Layer Guidance and MOSS Image Edit references (its **Reference images** field). There the extension adds only what reForge lacks, without changing any reForge file:

- **The MOSS schedule type** - upstream's exact sigma grid, which the [4-step LoRA](#-4-step-lora) was trained on
- **Layout prompts kept whole** - with sd-dynamic-prompts on, and with a palette's `#` colors in the layout, which reForge always reads as prompt comments. A `#` comment runs to the end of its line: put LoRA tags before the layout or on a line of their own
- **[LoRAs per box](#-loras-per-box)** - a `<lora:...>` in an item's caption acts only inside its box, with the same settings under **Settings → MOSS-Image**

<p align="center"><img src=".github/images/reforge_regional.jpg" alt="Two young women in jeans and t-shirts on reForge, same seed: with no LoRA; with a hips slider and an age slider on the whole picture, where both grow old; and with the hips slider in the left box and the age slider in the right one, where only the left woman gets wider hips and only the right one grows old" width="900"></p>
<p align="center"><sub>reForge, SFT INT8 with the 8-step DMD LoRA, one pass per LoRA - RTX 2070</sub></p>

Two things stay Forge Neo only: the [smaller text encoders](#-smaller-text-encoders) with their adapters (reForge takes the 9B), and the negative-pass block skipping, which is reForge's own **Skip Layer Guidance** there.

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/moss-image-forge-neo`
4. Click **Install** and restart the WebUI
5. Download the files from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) and place them in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| MOSS-Image checkpoint | `moss_image_sft_int8_convrot` - or `moss_image_base_int8_convrot` for the Base model | `models/Stable-diffusion` |
| Qwen3.5 9B text encoder | `qwen3.5_9b_int8_convrot` | `models/text_encoder` |
| FLUX.2 autoencoder | `flux2-vae` | `models/VAE` |

6. Restart Forge Neo, so the new text encoder shows up in the list
7. Pick the **Moss-Image** UI preset (**moss** on an older Forge Neo), the checkpoint, and the text encoder and autoencoder under **VAE / Text Encoder**

> [!Note]
> Tested with the INT8 files of the SFT and Base models, on an NVIDIA A40 and an RTX A6000. The BF16 files of the same repository have not been tested yet. The 8-step LoRA and the editing LoRAs were tested with the INT8 SFT model.

---

## ⚙️ Recommended Settings

| Sampler | Schedule type | Steps | CFG |
| :--- | :--- | :--- | :--- |
| Euler | MOSS | 50 | 3 |

A newer Forge Neo has a **Moss-Image** preset of its own (Heun, Linear Quadratic, 30 steps, CFG 5): to start from the values above, set them on that preset in Forge's **Preset Editor**, or save them there as a new preset. On an older Forge Neo the **moss** preset sets these values; change them on the **MOSS** page of **Settings** and the preset keeps yours. Leave the **negative prompt** empty with the SFT model; with the Base model, the user guide suggests `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`. Use sides that are a multiple of 16.

---

## 💡 Tips

- Write full captions - the scene, the objects, where they are, and the exact text in quotes
- Use Euler and the MOSS schedule; Simple gives nearly the same steps
- New text encoder files appear in the list after a restart of Forge Neo
- Write "a young woman in her twenties" instead of "girl": MOSS draws a child for "girl"
- Text of up to about 40 words comes out right; a full page of text is too much for the model
- Pictures of 1 to 2 megapixels work best
- Faint vertical stripes on a smooth sky or wall are a known quirk of the model; two DeBand LoRAs by MATLOWAI used together, both at strength 1, are reported to remove them
- Before uninstalling, switch the UI preset to another one

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)** by the OpenMOSS Team - the model and its reference pipeline
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** by comfyanonymous and Comfy-Org - the Qwen3.5 implementation this port follows, and the INT8 files
- **[Qwen3.5](https://huggingface.co/Qwen)** by the Qwen team - the text encoder
- **[lodestones](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)** - the 8-step LoRA
- **[lvladikov](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA)** - the 4-step LoRA
- **[akhaliq](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps)** - the first 4-step LoRA
- **[chinoll](https://huggingface.co/chinoll/Moss-Image-Edit)** - the MOSS Image Edit LoRA and its [reference code](https://github.com/Chenkin-x/Moss-Image-Edit)
- **[NineCrowns](https://civitai.com/models/3045473)** - the CROWN Anime2Real LoRA
- **[bakapotatolord](https://github.com/bakapotatolord/moss-image-smaller-encoder)** - the adapters for the smaller text encoders, inspired by [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj) by nicolab28
- **[Transformers](https://github.com/huggingface/transformers)** by Hugging Face - the Qwen3.5 reference
- **[SillySilk](https://github.com/SillySilk/Forge-Neo-Silk-Custom)** - MOSS Regional LoRA, the approach the LoRAs per box follow ([discussion](https://github.com/Haoming02/sd-webui-forge-classic/discussions/1645))

The MOSS-Image weights are released by the OpenMOSS Team under the Apache License 2.0; this extension does not include them.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/moss-image-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/moss-image-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
