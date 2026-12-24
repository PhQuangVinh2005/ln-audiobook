"""Small isolated engine interface; deliberately not imported by production S8."""
from dataclasses import dataclass
from importlib.metadata import version
from typing import Protocol


@dataclass
class Render:
    samples: object
    sample_rate: int


class Engine(Protocol):
    def speak(self, text: str, voice: str, seed: int) -> Render: ...


def f5_duration_frames(samples, rate, transcript, text, speed):
    """Mirror the checked upstream duration rule, but never silently clamp."""
    if rate <= 0 or speed <= 0 or not transcript:
        raise ValueError("Invalid F5 duration inputs")
    reference = int(samples * 24000 / rate) // 256
    effective_speed = .3 if len(text.encode("utf-8")) < 10 else speed
    return reference + int(reference / len(transcript.encode("utf-8")) *
                           len(text.encode("utf-8")) / effective_speed)


# Upstream F5 gives a line time by its UTF-8 bytes, which leaves a one- or two-word line no room
# to start and finish a word. Below this many letters a line gets a fixed base as well.
SHORT_LINE = {"below_letters": 20, "base_s": .8, "per_letter_s": .04}
QUOTES = str.maketrans("", "", "“”‘\"«»")


def is_short_line(text):
    return sum(c.isalpha() for c in text) < SHORT_LINE["below_letters"]


def f5_plan(samples, rate, transcript, text, speed):
    """The text given to F5 and its total frames, reference included.

    Quotation marks are silent but cost time and disturb short lines, so those lose them.
    Longer lines keep the upstream rule, and with it their existing audio.
    """
    total = f5_duration_frames(samples, rate, transcript, text, speed)
    if not is_short_line(text):
        return text, total
    text = text.translate(QUOTES).strip() or text
    letters = sum(c.isalpha() for c in text)
    reference = int(samples * 24000 / rate) // 256
    natural = reference / len(transcript.encode("utf-8")) * len(text.encode("utf-8"))
    floor = (SHORT_LINE["base_s"] + SHORT_LINE["per_letter_s"] * letters) * 24000 / 256
    return text, reference + round(max(natural, floor) / speed)


class VieNeuEngine:
    def __init__(self, config):
        from vieneu import Vieneu
        if version("vieneu") != config["sdk_version"]:
            raise ValueError("VieNeu SDK version differs from audition identity")
        self.config = config
        self.model = Vieneu(mode="v3turbo", backbone_repo=config["model"],
                            moss_tokenizer=config["codec"], model_subfolder="update",
                            backend="pytorch", device="cuda", dtype="bfloat16",
                            max_batch_size=1, max_streams=1)
        self.voices = {name for _, name in self.model.list_preset_voices()}

    def speak(self, text, voice, seed):
        import torch
        if voice not in self.voices:
            raise ValueError("Auditions accept installed presets only")
        torch.manual_seed(seed)
        return Render(self.model.infer(text, voice=voice, temperature=self.config["temperature"],
                                       apply_watermark=False), self.model.sample_rate)


class F5Engine:
    def __init__(self, config):
        from omegaconf import OmegaConf
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        if version("f5-tts") != config["sdk_version"]:
            raise ValueError("F5 package version differs from audition identity")
        self.config = config
        import jieba
        jieba.dt.tmp_dir = config["cache"]
        arch = OmegaConf.to_container(OmegaConf.load(config["architecture"]).model.arch)
        self.vocoder = load_vocoder("vocos", is_local=True, local_path=config["vocoder"], device="cuda")
        self.model = load_model(DiT, arch, config["checkpoint"], vocab_file=config["vocab"],
                                ode_method="euler", device="cuda")
        self.references = {}
        import soundfile as sf
        import torch
        for voice, ref in config["references"].items():
            if ref.get("provenance") not in {"generated-preset", "author-demo", "user-own-labelled"}:
                raise ValueError("Unapproved reference provenance")
            samples, rate = sf.read(ref["path"], dtype="float32")
            if samples.ndim != 1 or not ref["text"].strip() or rate <= 0:
                raise ValueError("Reference needs mono audio and an exact nonempty transcript")
            self.references[voice] = ((torch.from_numpy(samples.copy())[None], rate), ref["text"])

    def speak(self, text, voice, seed):
        import numpy as np
        from f5_tts.infer.utils_infer import infer_batch_process
        from f5_tts.model.utils import seed_everything
        if voice not in self.references:
            raise ValueError("Unknown approved reference")
        seed_everything(seed)
        np.random.seed(seed)
        audio, transcript = self.references[voice]
        transcript = transcript.rstrip() + (" " if transcript.rstrip().endswith(".") else ". ")
        import inspect
        cap = inspect.signature(self.model.sample).parameters["max_duration"].default
        text, frames = f5_plan(audio[0].shape[-1], audio[1], transcript, text, self.config["speed"])
        if frames > cap:
            raise ValueError("F5 duration would exceed its cap; do not silently truncate")
        # One external chunk per call, avoiding the upstream byte-based re-chunker.
        # Do not use API.infer(seed=...): this checkout fails to assign self.seed.
        samples, rate, _ = next(infer_batch_process(
            audio, transcript, [text], self.model, self.vocoder, progress=None,
            cross_fade_duration=0, nfe_step=self.config["nfe"], cfg_strength=self.config["cfg"],
            speed=self.config["speed"], sway_sampling_coef=self.config["sway"],
            target_rms=self.config["target_rms"], device="cuda",
            # Half a frame up, because upstream truncates seconds back to frames.
            fix_duration=(frames + .5) * 256 / 24000 if is_short_line(text) else None))
        return Render(samples, rate)


def f5_profile(config, profile_id):
    """Resolve an addressable private profile without loading F5 or VieNeu."""
    profiles = config.get("f5_profiles", {})
    if profile_id not in profiles:
        raise ValueError("Unknown configured F5 profile")
    profile = profiles[profile_id]
    if profile.get("engine") != "f5" or profile.get("name_mode") != "A":
        raise ValueError("F5 profile must select the approved original-Romaji mode")
    settings = dict(config["f5_settings"])
    settings["references"] = {profile["voice"]: profile["reference"]}
    return settings, profile["voice"]


def create_engine(kind, config):
    if kind == "vieneu":
        raise ValueError("VieNeu is retired; historical files are retained")
    if kind == "f5":
        return F5Engine(config)
    if kind == "piper":
        from lnab.services.piper_engine import PiperCore, discover_piper
        if config.get("use_cuda", False):
            raise ValueError("Piper CUDA is not enabled; CPU only")
        return PiperCore(discover_piper(config["models"]), config["scratch"])
    raise ValueError("Unknown audition engine")
