"""Download the demorphing models (~800 MB) into data/demorph/models, from their public sources:

  U-Net          huggingface.co/nitishshukla/pretrained-weights   (llm_demorph/qwen/unet)
  ArcFace IR-101 huggingface.co/minchul/cvlface_arcface_ir101_webface4m
  dlib landmarks dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

    uv run python -m demorph_lab.download
"""
import bz2
import os
import shutil
import urllib.request

from huggingface_hub import hf_hub_download, snapshot_download

from .faces import path

DLIB_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"


def main():
    out = path("models")
    os.makedirs(os.path.join(out, "unet"), exist_ok=True)
    for f in ("config.json", "diffusion_pytorch_model.safetensors"):
        src = hf_hub_download("nitishshukla/pretrained-weights", f"llm_demorph/qwen/unet/{f}")
        shutil.copyfile(src, os.path.join(out, "unet", f))
    print("U-Net ready")
    snapshot_download("minchul/cvlface_arcface_ir101_webface4m", local_dir=os.path.join(out, "arcface"),
                      ignore_patterns=["model.safetensors"])
    print("ArcFace ready")
    dat = os.path.join(out, "shape_predictor_68_face_landmarks.dat")
    if not os.path.exists(dat):
        with urllib.request.urlopen(DLIB_URL) as r, open(dat, "wb") as f:
            f.write(bz2.decompress(r.read()))
    print("dlib landmarks ready")
    for need in ("unet/config.json", "arcface/pretrained_model/model.pt", "arcface/wrapper.py", "shape_predictor_68_face_landmarks.dat"):
        assert os.path.exists(os.path.join(out, need)), f"missing {need}"
    print("models ready in", out)


if __name__ == "__main__":
    main()
