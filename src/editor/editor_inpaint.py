# src/editor/editor_inpaint.py
import os
import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F


# -------------------- PIL HELPERS --------------------
def to_pil_rgb(x: Image.Image, size=512) -> Image.Image:
    return x.convert("RGB").resize((size, size), Image.BICUBIC)


def to_pil_gray(x: Image.Image, size=512) -> Image.Image:
    return x.convert("L").resize((size, size), Image.BICUBIC)


def maybe_invert_sketch(skt_l: Image.Image) -> Image.Image:
    """
    ControlNet scribble typically expects white strokes on black background.
    If sketch looks black-on-white (bright background), invert.
    """
    arr = np.array(skt_l, dtype=np.uint8)
    if arr.mean() > 127:  # mostly white => invert
        return ImageOps.invert(skt_l)
    return skt_l


def pil_to_torch_mask01(mask_l: Image.Image) -> torch.Tensor:
    """
    PIL L -> torch float mask in [0,1], shape (1,H,W)
    """
    arr = np.array(mask_l.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def torch_mask_dilate(mask01: torch.Tensor, k: int) -> torch.Tensor:
    """
    mask01: (1,H,W) or (H,W) float in [0,1]
    """
    if k <= 0:
        return mask01
    if mask01.ndim == 2:
        mask01 = mask01[None, ...]
    pad = k // 2
    x = mask01.unsqueeze(0)  # (1,1,H,W)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
    return x.squeeze(0)      # (1,H,W)


def torch_mask_erode(mask01: torch.Tensor, k: int) -> torch.Tensor:
    """
    erosion via dilation on inverted mask
    """
    if k <= 0:
        return mask01
    if mask01.ndim == 2:
        mask01 = mask01[None, ...]
    inv = 1.0 - mask01
    inv_d = torch_mask_dilate(inv, k)
    return 1.0 - inv_d


def mask01_to_pil(mask01: torch.Tensor) -> Image.Image:
    """
    mask01: (1,H,W) or (H,W) float in [0,1]
    -> PIL L (0..255)
    """
    if mask01.ndim == 3:
        mask01 = mask01.squeeze(0)
    m = (mask01.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(m, mode="L")


def composite_pixels(orig_rgb: Image.Image, gen_rgb: Image.Image, mask_soft_l: Image.Image) -> Image.Image:
    """
    Final = alpha*gen + (1-alpha)*orig
    mask_soft_l: PIL 'L' where 255 = replace, 0 = keep
    """
    orig = np.array(orig_rgb, dtype=np.float32) / 255.0
    gen  = np.array(gen_rgb, dtype=np.float32) / 255.0
    a    = np.array(mask_soft_l.convert("L"), dtype=np.float32) / 255.0
    if a.ndim == 2:
        a = a[..., None]
    out = a * gen + (1.0 - a) * orig
    out = (out * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


# -------------------- EDITOR --------------------
class DiffusionInpaintEditor:
    """
    SD1.5 Inpainting + ControlNet Scribble.
    QUALITY MODE default: steps=25, guidance=6.0, control_scale=1.4
    Optional LCM later (keep OFF for now).
    """

    def __init__(
        self,
        device="cuda",
        dtype=torch.float16,
        model_id_inpaint="runwayml/stable-diffusion-inpainting",
        controlnet_id="lllyasviel/control_v11p_sd15_scribble",
        use_lcm=False,
        lcm_lora_id="latent-consistency/lcm-lora-sdv1-5",
        hf_home=None,
        offline=False,
    ):
        self.device = device
        self.dtype = dtype
        self.use_lcm = use_lcm

        # Optional: force cache location (useful on clusters)
        if hf_home:
            os.environ["HF_HOME"] = hf_home
            os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_home, "hub")
            os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_home, "transformers")

        # Offline mode (no network)
        self.local_files_only = bool(offline)
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        try:
            from diffusers import (
                ControlNetModel,
                StableDiffusionControlNetInpaintPipeline,
                LCMScheduler,
            )
        except Exception as e:
            raise RuntimeError(
                "diffusers not installed / too old.\n"
                "Install/upgrade:\n"
                "  pip install -U diffusers transformers accelerate safetensors\n"
                f"Original error: {e}"
            )

        print(f"🚀 Loading ControlNet (scribble): {controlnet_id}")
        controlnet = ControlNetModel.from_pretrained(
            controlnet_id,
            torch_dtype=dtype,
            local_files_only=self.local_files_only,
        )

        print(f"🚀 Loading SD Inpaint + ControlNet: {model_id_inpaint}")
        pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            model_id_inpaint,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=self.local_files_only,
        )

        pipe = pipe.to(device)

        # Memory optimizations
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        # Optional LCM (later)
        if use_lcm:
            print(f"⚡ Loading LCM LoRA: {lcm_lora_id}")
            pipe.load_lora_weights(lcm_lora_id, local_files_only=self.local_files_only)
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

        self.pipe = pipe
        print("✅ Diffusion editor ready.")

    @torch.no_grad()
    def generate(
        self,
        image_rgb: Image.Image,
        mask_l: Image.Image,
        sketch_l: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 25,              # QUALITY DEFAULT
        guidance: float = 6.0,        # QUALITY DEFAULT
        control_scale: float = 1.4,   # QUALITY DEFAULT
        seed: int = 42,
        size: int = 512,
    ) -> Image.Image:
        """
        Returns generated RGB (size x size).
        Expects:
          - image_rgb: RGB
          - mask_l: L where 255=inpaint region
          - sketch_l: L scribble (white strokes on black)
        """
        # Resize + sanitize
        image_rgb = to_pil_rgb(image_rgb, size=size)
        mask_l = to_pil_gray(mask_l, size=size)
        sketch_l = to_pil_gray(sketch_l, size=size)
        sketch_l = maybe_invert_sketch(sketch_l)

        # Ensure mask is hard 0/255 (diffusers inpaint expects binary-ish)
        m = np.array(mask_l, dtype=np.uint8)
        m = (m > 127).astype(np.uint8) * 255
        mask_l = Image.fromarray(m, mode="L")

        generator = torch.Generator(device=self.device).manual_seed(int(seed))

        # If LCM: keep guidance low
        if self.use_lcm:
            guidance = float(min(guidance, 2.0))

        out = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            image=image_rgb,
            mask_image=mask_l,
            control_image=sketch_l,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            controlnet_conditioning_scale=float(control_scale),
            generator=generator,
        ).images[0]

        return out
