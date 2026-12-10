"""
Shared sampling utilities for SD-CN-Animation ComfyUI nodes.
"""

import torch
import numpy as np
import logging
from PIL import Image

import comfy.sample
import latent_preview

logger = logging.getLogger(__name__)


def get_conds_for_frame(positive, negative, frame_index):
    """
    Slice batched positive/negative conditioning to one frame: scheduled prompts
    (e.g. FizzNodes BatchPromptSchedule) and ControlNet hints applied with a batch
    of images (e.g. a preprocessed video through Apply ControlNet). Each frame is
    sampled on its own, so without this ComfyUI would use hint 0 for every frame.
    """
    cnets = {}
    return _cond_for_frame(positive, frame_index, cnets), _cond_for_frame(negative, frame_index, cnets)


def _cond_for_frame(conditioning, frame_index, cnets):
    sliced = []
    for t in conditioning:
        tensor, d = t[0], t[1]
        batch = tensor.shape[0]
        if batch > 1:
            idx = min(frame_index, batch - 1)
            tensor = tensor[idx:idx+1]
            # Slice only dict tensors that are batched per-frame alongside the cond tensor
            d = {k: v[idx:idx+1] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == batch else v
                 for k, v in d.items()}
        if d.get('control') is not None:
            d = d.copy()
            d['control'] = _control_for_frame(d['control'], frame_index, cnets)
        sliced.append([tensor, d])
    return sliced


def _control_for_frame(control, frame_index, cnets):
    """
    ControlNet chain with batched hints sliced to frame_index. Results are cached
    in cnets so positive and negative keep sharing one object and can batch.
    """
    if control is None:
        return None
    if control in cnets:
        return cnets[control]
    prev = _control_for_frame(control.previous_controlnet, frame_index, cnets)
    hint = control.cond_hint_original
    batched = hint is not None and hint.shape[0] > 1
    if batched or prev is not control.previous_controlnet:
        c = control.copy()
        c.set_previous_controlnet(prev)
        if batched:
            idx = min(frame_index, hint.shape[0] - 1)
            c.cond_hint_original = hint[idx:idx+1]
    else:
        c = control
    cnets[control] = c
    return c


def histogram_match_tensor(source, reference):
    """
    Match histogram of source image to reference image in LAB color space.
    LAB matching preserves hue relationships (the A/B channels encode color),
    unlike RGB matching which adjusts each channel independently and can't
    correct hue shifts (e.g., green skulls stay green after RGB matching).

    Both inputs are (1, H, W, 3) float32 tensors in [0, 1].
    Returns matched tensor in same format.
    """
    from skimage.exposure import match_histograms
    import cv2

    src_np = (source[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    ref_np = (reference[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    # Convert RGB -> LAB so histogram matching operates on lightness + hue channels
    src_lab = cv2.cvtColor(src_np, cv2.COLOR_RGB2LAB)
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB)

    matched_lab = match_histograms(src_lab, ref_lab, channel_axis=-1)
    matched_lab = np.clip(matched_lab, 0, 255).astype(np.uint8)

    matched = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2RGB)
    matched = matched.astype(np.float32) / 255.0
    return torch.from_numpy(matched).unsqueeze(0).to(source.device)


def apply_controlnet(positive, negative, control_net, hint_image, strength, vae):
    """
    Apply a ControlNet hint to positive and negative, matching ComfyUI's ControlNetApplyAdvanced.
    Both share one ControlNet object per previous control so cond and uncond can batch together.
    hint_image: (1, H, W, 3) float32 [0,1]
    """
    if strength == 0 or control_net is None:
        return positive, negative

    control_hint = hint_image.movedim(-1, 1)  # (1, 3, H, W)
    cnets = {}
    out = []
    for conditioning in (positive, negative):
        c = []
        for t in conditioning:
            d = t[1].copy()
            prev_cnet = d.get('control', None)
            if prev_cnet not in cnets:
                c_net = control_net.copy().set_cond_hint(control_hint, strength, vae=vae)
                c_net.set_previous_controlnet(prev_cnet)
                cnets[prev_cnet] = c_net
            d['control'] = cnets[prev_cnet]
            d['control_apply_to_uncond'] = False
            c.append([t[0], d])
        out.append(c)
    return out[0], out[1]


def do_sample(model, vae, positive, negative, image_tensor, seed, steps, cfg,
              sampler_name, scheduler, denoise, noise_mask=None, disable_pbar=True):
    """
    Perform img2img-style sampling: encode image -> add noise -> sample -> decode.

    image_tensor: (1, H, W, 3) float32 [0,1] - the init image
    noise_mask: (1, H, W) float32 [0,1] or None - inpaint mask (1=denoise, 0=keep)
    Returns: (1, H, W, 3) float32 [0,1] decoded image
    """
    # Encode to latent
    latent = vae.encode(image_tensor[:, :, :, :3])  # (1, 4, H//8, W//8)
    latent = comfy.sample.fix_empty_latent_channels(model, latent)

    # Prepare noise
    noise = comfy.sample.prepare_noise(latent, seed)

    # Prepare noise mask for inpainting (latent resolution)
    latent_mask = None
    if noise_mask is not None:
        # Reshape mask to (B, 1, H, W) — ComfyUI handles resizing internally
        mask_4d = noise_mask.reshape((-1, 1, noise_mask.shape[-2], noise_mask.shape[-1]))
        latent_mask = mask_4d

    # Sample
    callback = latent_preview.prepare_callback(model, steps)
    samples = comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler,
        positive, negative, latent,
        denoise=denoise,
        noise_mask=latent_mask,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed
    )

    # Decode
    decoded = vae.decode(samples)  # (1, H, W, 3)
    return decoded


def frame_to_preview(frame_tensor, max_size=512, frame_num=None, total_frames=None):
    """
    Convert a (1, H, W, 3) float32 [0,1] tensor to a ComfyUI preview tuple.
    Returns ("JPEG", PIL.Image, max_size) for use with ProgressBar.update_absolute().
    Optionally overlays frame counter text.
    """
    img_np = (frame_tensor[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)

    if frame_num is not None and total_frames is not None:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(pil_img)
        text = f"Frame {frame_num}/{total_frames}"
        font_size = max(24, pil_img.height // 16)
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:  # Pillow < 10.1 has no size argument
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        x, y = pil_img.width - tw - 12, 8
        draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return ("JPEG", pil_img, max_size)
