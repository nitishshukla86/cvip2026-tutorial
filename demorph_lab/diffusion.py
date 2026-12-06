"""The demorpher: a conditional DDPM whose U-Net sees the noisy parent pair (6 ch), the morph (3 ch) and the condition c."""
import numpy as np
import PIL.Image
import torch
from torchvision import transforms

from . import faces

SIZE = 256
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
_tf = transforms.Compose([transforms.ToTensor(), transforms.Resize((SIZE, SIZE), antialias=False),
                          transforms.Normalize(MEAN.tolist(), STD.tolist())])


def load_unet(device="cpu"):
    from diffusers import UNet2DConditionModel
    return UNet2DConditionModel.from_pretrained(faces.path("models", "unet")).to(device).eval()


def scheduler():
    from diffusers import DDPMScheduler
    return DDPMScheduler(num_train_timesteps=1000)


def load_c(name):
    """Precomputed condition c (MLLM middle-layer hidden states) with its prompt; tensor [1, N, d]."""
    d = torch.load(faces.path("features", name + ".pt"))
    return d["c"].float()[None], d


def to_tensor(img):
    return _tf(np.asarray(faces.load(img)))[None]


def to_images(y):
    """[1, 6, H, W] in normalised space -> two PIL images."""
    v = y[0].detach().float().cpu().view(2, 3, SIZE, SIZE) * STD.view(1, 3, 1, 1) + MEAN.view(1, 3, 1, 1)
    return [PIL.Image.fromarray((h.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)) for h in v]


def add_noise(sched, y0, t, seed=0):
    """Forward process: y_t = sqrt(abar_t) y_0 + sqrt(1 - abar_t) eps."""
    eps = torch.randn(y0.shape, generator=torch.Generator().manual_seed(seed))
    return sched.add_noise(y0, eps, torch.tensor([t])), eps


@torch.no_grad()
def sample(unet, x, c, steps=50, seed=0, record=False):
    """Start from noise; at every step the U-Net gets [y_t, x] and cross-attends to c. Returns the pair (and states)."""
    sched = scheduler()
    g = torch.Generator().manual_seed(seed)
    y = torch.randn((1, 6, SIZE, SIZE), generator=g)
    sched.set_timesteps(steps)
    states = [y.clone()] if record else None
    for t in sched.timesteps:
        e = unet(torch.cat([y, x], dim=1), t, encoder_hidden_states=c).sample
        y = sched.step(e, t, y, generator=g).prev_sample
        if record:
            states.append(y.clone())
    return (to_images(y), states) if record else to_images(y)
