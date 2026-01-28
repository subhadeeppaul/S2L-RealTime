# src/editor/latent_lock_editor.py
# ✅ FULL RECTIFIED VERSION (fixes PIL (1,1,512) dtype error in batch)
# - TEXT-FREE (no prompt)
# - MASK-FREE for user (mask predicted by locator)
# - Stage-A: latent lock every step
# - Stage-B: pixel composite with robust (H,W) alpha mask generation

import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch
import torch.nn.functional as F


# -------------------- small utils --------------------
def to_pil_rgb(x: Image.Image, size=512) -> Image.Image:
    return x.convert("RGB").resize((size, size), Image.BICUBIC)


def to_pil_gray(x: Image.Image, size=512) -> Image.Image:
    return x.convert("L").resize((size, size), Image.BICUBIC)


def maybe_invert_sketch(skt: Image.Image) -> Image.Image:
    # prefer white strokes on black bg for scribble control
    arr = np.array(skt, dtype=np.uint8)
    if arr.mean() > 127:
        return ImageOps.invert(skt)
    return skt


def pil_to_torch_rgb01(pil: Image.Image) -> torch.Tensor:
    arr = np.array(pil.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3,H,W)


def pil_to_torch_gray01(pil: Image.Image) -> torch.Tensor:
    arr = np.array(pil.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]  # (1,H,W)


def mask_to_pil(mask01: torch.Tensor) -> Image.Image:
    """
    mask01: (H,W) or (1,H,W) or (1,1,H,W) float [0,1]
    -> PIL L
    """
    t = mask01
    while t.ndim > 2:
        t = t.squeeze(0)
    m = (t.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(m, mode="L")


def torch_mask_dilate(mask01: torch.Tensor, k: int) -> torch.Tensor:
    """
    mask01: (H,W) or (1,H,W)
    returns: (1,H,W)
    """
    if k <= 0:
        return mask01 if mask01.ndim == 3 else mask01[None, ...]
    t = mask01
    if t.ndim == 2:
        t = t[None, ...]  # (1,H,W)
    pad = k // 2
    x = t.unsqueeze(0)  # (1,1,H,W)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
    return x.squeeze(0)  # (1,H,W)


def torch_mask_erode(mask01: torch.Tensor, k: int) -> torch.Tensor:
    """
    erosion via dilation on inverted mask
    mask01: (H,W) or (1,H,W)
    returns: (1,H,W)
    """
    if k <= 0:
        return mask01 if mask01.ndim == 3 else mask01[None, ...]
    t = mask01
    if t.ndim == 2:
        t = t[None, ...]
    inv = 1.0 - t
    inv_d = torch_mask_dilate(inv, k)
    return 1.0 - inv_d


def _safe_resize_mask01(mask01: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    mask01: (H,W) or (1,H,W) or (1,1,H,W)
    returns: (1,1,H,W)
    """
    t = mask01
    if t.ndim == 2:
        t = t[None, None]
    elif t.ndim == 3:
        t = t[None]
    # (1,1,h,w)
    if t.shape[-2:] != (H, W):
        t = F.interpolate(t, size=(H, W), mode="nearest")
    return t.clamp(0, 1)


def _to_hw_numpy(mask_any: torch.Tensor) -> np.ndarray:
    """
    Robust conversion to (H,W) numpy for PIL / masking.
    Accepts (1,1,H,W) or (1,H,W) or (H,W).
    """
    t = mask_any
    # squeeze all leading singleton dims until (H,W)
    while t.ndim > 2:
        t = t.squeeze(0)
    t = t.clamp(0, 1)
    return t.detach().float().cpu().numpy()  # (H,W)


def _composite_np(orig01: np.ndarray, gen01: np.ndarray, alpha01: np.ndarray) -> np.ndarray:
    """
    orig01/gen01: (H,W,3) float [0,1]
    alpha01: (H,W) float [0,1] 1=use gen
    """
    a = alpha01[..., None]
    out = a * gen01 + (1.0 - a) * orig01
    return np.clip(out, 0.0, 1.0)


# -------------------- Latent Lock Editor (TEXT-FREE) --------------------
class LatentLockEditor:
    """
    TEXT-FREE, MASK-FREE(user) editor.

    Stage-A: latent lock outside predicted region at EVERY denoising step.
    Stage-B: pixel composite (feather) to guarantee near-zero drift.
    """

    def __init__(
        self,
        device="cuda",
        dtype=torch.float16,
        sd_id="runwayml/stable-diffusion-v1-5",
        controlnet_id="lllyasviel/control_v11p_sd15_scribble",
        use_lcm=False,
        lcm_lora_id="latent-consistency/lcm-lora-sdv1-5",
        enable_xformers=True,
    ):
        self.device = device
        self.dtype = dtype
        self.use_lcm = use_lcm

        try:
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, LCMScheduler
        except Exception as e:
            raise RuntimeError(
                "diffusers missing/old. Install:\n"
                "  pip install -U diffusers transformers accelerate safetensors peft\n"
                f"Original error: {e}"
            )

        print(f"🚀 Loading ControlNet(scribble): {controlnet_id}")
        controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)

        print(f"🚀 Loading SD1.5 ControlNet pipeline: {sd_id}")
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            sd_id,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
        ).to(device)

        if enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        if use_lcm:
            print(f"⚡ Loading LCM LoRA: {lcm_lora_id}")
            pipe.load_lora_weights(lcm_lora_id)
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

        self.pipe = pipe
        self.vae = pipe.vae
        self.unet = pipe.unet
        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer
        self.controlnet = pipe.controlnet
        self.scheduler = pipe.scheduler

        self._uncond_emb = None  # cached unconditional embedding (text-free)

        print("✅ LatentLockEditor (TEXT-FREE) ready.")

    def _get_text_emb_textfree(self) -> torch.Tensor:
        """
        Returns (2,77,768) where both rows are unconditional.
        Cached for speed.
        """
        if self._uncond_emb is None:
            tokens = self.tokenizer(
                "",
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            uncond = self.text_encoder(tokens.input_ids.to(self.device))[0]  # (1,77,768)
            self._uncond_emb = uncond
        return torch.cat([self._uncond_emb, self._uncond_emb], dim=0)

    @torch.no_grad()
    def edit(
        self,
        image_rgb_512: Image.Image,
        sketch_l_512: Image.Image,
        mask01_512: torch.Tensor,          # (1,512,512) or (512,512) in {0,1}
        steps: int = 20,
        guidance: float = 1.0,             # text-free: keep near 1.0 (LCM will clamp)
        control_scale: float = 1.0,
        strength: float = 0.80,
        seed: int = 42,
        mask_dilate_latent: int = 3,
        lock_strength: float = 1.0,

        # Stage-B pixel composite
        pixel_composite: bool = True,
        pixel_feather_radius: float = 6.0,
        pixel_dilate: int = 9,
        pixel_erode: int = 0,
    ) -> Image.Image:
        device = self.device
        dtype = self.dtype

        if self.use_lcm:
            guidance = float(min(guidance, 2.0))

        # --------- text-free embeddings ---------
        text_emb = self._get_text_emb_textfree()  # (2,77,768)

        # --------- image -> latent z0 ---------
        img_t = pil_to_torch_rgb01(image_rgb_512).unsqueeze(0).to(device=device, dtype=dtype)  # (1,3,512,512)
        img_t = 2.0 * img_t - 1.0
        z0 = self.vae.encode(img_t).latent_dist.sample()
        z0 = 0.18215 * z0

        # --------- control image ---------
        skt_t = pil_to_torch_gray01(sketch_l_512).unsqueeze(0).to(device=device, dtype=dtype)  # (1,1,512,512)
        skt_t = skt_t.repeat(1, 3, 1, 1)

        # --------- mask -> latent mask (64x64) ---------
        m = mask01_512
        if m.ndim == 2:
            m = m[None, ...]  # (1,H,W)
        # make (1,1,512,512)
        m4 = _safe_resize_mask01(m, 512, 512).to(device=device, dtype=dtype)  # (1,1,512,512)

        m_lat = F.interpolate(m4, size=(z0.shape[-2], z0.shape[-1]), mode="nearest")  # (1,1,64,64)
        if mask_dilate_latent > 0:
            k = int(mask_dilate_latent)
            pad = k // 2
            m_lat = F.max_pool2d(m_lat, kernel_size=k, stride=1, padding=pad)
        m_lat = m_lat.clamp(0, 1)

        # --------- scheduler ---------
        self.scheduler.set_timesteps(int(steps), device=device)
        timesteps = self.scheduler.timesteps

        strength = float(np.clip(strength, 0.0, 1.0))
        t_start_index = int(len(timesteps) * strength)
        t_start_index = min(max(t_start_index, 0), len(timesteps) - 1)
        timesteps_run = timesteps[t_start_index:]

        # fixed noise (critical)
        g = torch.Generator(device=device).manual_seed(int(seed))
        noise = torch.randn(z0.shape, device=z0.device, dtype=z0.dtype, generator=g)

        # init at start timestep
        latents = self.scheduler.add_noise(z0, noise, timesteps_run[0])

        # --------- denoising with latent lock ---------
        for i, t in enumerate(timesteps_run):
            latent_in = torch.cat([latents] * 2, dim=0)

            down_res, mid_res = self.controlnet(
                latent_in,
                t,
                encoder_hidden_states=text_emb,
                controlnet_cond=skt_t.repeat(2, 1, 1, 1),
                conditioning_scale=float(control_scale),
                return_dict=False,
            )

            noise_pred = self.unet(
                latent_in,
                t,
                encoder_hidden_states=text_emb,
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res,
                return_dict=False,
            )[0]

            nu, nc = noise_pred.chunk(2)
            noise_pred = nu + float(guidance) * (nc - nu)

            step_out = self.scheduler.step(noise_pred, t, latents)
            latents_next = step_out.prev_sample

            if i < len(timesteps_run) - 1:
                t_next = timesteps_run[i + 1]
                z_orig_next = self.scheduler.add_noise(z0, noise, t_next)
            else:
                z_orig_next = z0

            bg = (float(lock_strength) * z_orig_next) + ((1.0 - float(lock_strength)) * latents_next)
            latents = (m_lat * latents_next) + ((1.0 - m_lat) * bg)

        # --------- decode generated ---------
        latents = (1.0 / 0.18215) * latents
        dec = self.vae.decode(latents).sample
        dec = (dec / 2.0 + 0.5).clamp(0, 1)
        gen01 = dec[0].permute(1, 2, 0).detach().float().cpu().numpy()  # (512,512,3)

        # orig in [0,1]
        orig01 = ((img_t[0].permute(1, 2, 0).detach().float().cpu().numpy()) + 1.0) / 2.0
        orig01 = np.clip(orig01, 0.0, 1.0)

        if not pixel_composite:
            out_u8 = (gen01 * 255.0).astype(np.uint8)
            return Image.fromarray(out_u8, mode="RGB")

        # ==========================
        # Stage-B pixel composite (FIXED SHAPES)
        # ==========================
        m_img = _safe_resize_mask01(m4, 512, 512)  # (1,1,512,512)

        # apply pixel morphology on (H,W)/(1,H,W) safely
        if pixel_dilate > 0:
            m_img = torch_mask_dilate(m_img.squeeze(), int(pixel_dilate))  # -> (1,H,W)
        if pixel_erode > 0:
            m_img = torch_mask_erode(m_img.squeeze(), int(pixel_erode))    # -> (1,H,W)

        # convert to (H,W) numpy ALWAYS
        m_hw = _to_hw_numpy(m_img)  # (512,512) ✅

        alpha_pil = Image.fromarray((m_hw * 255.0).astype(np.uint8), mode="L")  # ✅ no crash
        if pixel_feather_radius and pixel_feather_radius > 0:
            alpha_pil = alpha_pil.filter(ImageFilter.GaussianBlur(radius=float(pixel_feather_radius)))

        alpha01 = np.array(alpha_pil, dtype=np.float32) / 255.0  # (H,W)

        out01 = _composite_np(orig01, gen01, alpha01)
        out_u8 = (out01 * 255.0).astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")
