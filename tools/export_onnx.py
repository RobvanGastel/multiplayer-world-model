"""Export the trained multiplayer world model to ONNX (plus quantized variants) for the browser demo in
web/ (tools/build_web.py packs them into it), and check each variant against the PyTorch rollout.

The browser runs the same streaming loop as MultiWrapperWorldModel.inference, split into three graphs:

* ``action.onnx``: both players' keys for one latent (2 x 2 frames x 4 keys) -> the combined action
  token. Runs once per latent; tiny, so it is never quantized.
* ``dit_<variant>.onnx``: one forward of the diffusion transformer on ONE latent frame, attending to a
  fixed-size kv cache of the previous ``n_context_latents`` frames. Called once per diffusion step,
  plus once to write the finished frame into the cache. The cache has a static shape so the graph is
  shape-static (WebGPU-friendly): unused (oldest) slots are masked out by ``past_valid``. RoPE only
  depends on position differences, so keys are cached already rotated at their absolute frame index
  (no per-call work on the cache), front-padding the cache is equivalent to a shorter cache, and the
  context prefill is just this same graph run frame by frame.
* ``decoder_<variant>.onnx``: one latent -> its 2 frames for both players. The causal decoder needs no
  history: decoding a latent alone matches decoding it with full context to ~0.2/255 per pixel.
  ``decoder_<variant>_1p.onnx`` decodes one player's view, so the browser can run a decoder per view
  on its own CPU core.

The DINOv3 encoder is not exported; the browser starts from the pre-encoded first latents of a held-out
match (``context.json``): 0-0, at the start of the countdown. The model generates the rest of it.

Usage:
    python -m tools.export_onnx --checkpoint runs/world_model/saves/world_model_step45000.pt \
        --codec runs/codec_20fps/codec.pt --data-root data/test --out-dir runs/onnx_web
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from tools.evaluation.evaluate_wm import puck_centroid
from wm.data.batch import VideoActionBatch
from wm.codec.model import VideoCodec
from wm.data.dataset import collate_multiplayer_action, create_multiplayer_loader, index_games
from wm.training.attention import QKLayerNorm, SelfAttention
from wm.world_model.action_configs import ActionTensors
from wm.world_model.multi_wrapper_world_model import MultiWrapperWorldModel
from wm.world_model.schedule import build_inference_schedule

VARIANTS = ("fp32", "fp16", "int8", "int8safe", "q4")


class _StepInputs:
    """Per-call inputs the patched temporal attentions read (set by DiTStep.forward): the additive key
    mask over the cache slots + the new frame, and the new frame's temporal RoPE cos/sin."""

    key_mask: torch.Tensor | None = None
    rope: tuple[torch.Tensor, torch.Tensor] | None = None


def _qk_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """QKLayerNorm as one LayerNormalization op + scale (the hand-written version is ~10 ONNX ops)."""
    assert isinstance(norm, QKLayerNorm), "only the layernorm QK-norm is used by these models"
    return F.layer_norm(x, x.shape[-1:], eps=norm.eps) * norm.qk_scale


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """apply_rotary_emb for x (b, t, heads, c) and cos/sin (t, c), with the pairwise rotation
    (x0, x1) -> (-x1, x0) written as a constant matmul instead of unflatten/unbind/stack."""
    c = x.shape[-1]
    rot = torch.zeros(c, c, dtype=x.dtype)
    rot[1::2, 0::2] = -torch.eye(c // 2)
    rot[0::2, 1::2] = torch.eye(c // 2)
    return x * cos[:, None] + (x @ rot) * sin[:, None]


def _attention(self, x, rotary_emb=None, return_kv=False, kv_cache=None):
    """SelfAttention.forward with fewer, fused-friendly ONNX ops (see _qk_norm/_rope); numerically the
    same. Two cases are needed here: bidirectional attention within a frame (no cache), and the DiT's
    temporal attention of one new frame against a cache of keys that are already rotated.

    RoPE scores only depend on position differences, so each frame's key is rotated once, at its
    absolute frame index, and cached that way in attention layout (B, heads, T, head_dim). The call
    then only rotates the new q and k (``_StepInputs.rope``) and attends to the cache with two small
    matmuls -- no concat, rotation or transposes of the cache. ``_StepInputs.key_mask`` replaces the
    causal mask so empty (front) cache slots are ignored."""
    bsz, seqlen, _ = x.shape
    kv_out = self.num_kv_heads * self.head_dim
    splits = [self.dim, kv_out, kv_out] + ([self.dim] if self.gating else [])
    q, k, v, *gating = self.wqkv(x).split(splits, dim=-1)
    q = _qk_norm(self.q_ln, q.view(bsz, seqlen, self.num_heads, self.head_dim))
    k = _qk_norm(self.k_ln, k.view(bsz, seqlen, self.num_kv_heads, self.head_dim))
    v = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim)

    if kv_cache is None:
        assert not self.causal and not self.gqa_enabled
        if rotary_emb is not None:
            q, k = _rope(q, *rotary_emb), _rope(k, *rotary_emb)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v)
        to_cache = None
    else:
        q, k = _rope(q, *_StepInputs.rope), _rope(k, *_StepInputs.rope)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, heads, 1, head_dim)
        k_cache, v_cache = kv_cache
        scores = torch.cat([q @ k_cache.transpose(-1, -2), (q * k).sum(-1, keepdim=True)], dim=-1)
        attn = torch.softmax(scores * self.head_dim**-0.5 + _StepInputs.key_mask, dim=-1)
        y = attn[..., :-1] @ v_cache + attn[..., -1:] * v
        to_cache = (k, v)
    y = y.transpose(1, 2).reshape(bsz, seqlen, self.dim)
    if self.gating:
        y = y * torch.sigmoid(gating[0])
    y = self.wo(y)
    return (y, to_cache) if return_kv else y


def _use_export_attention(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, SelfAttention):
            m.forward = types.MethodType(_attention, m)


def temporal_rope(w: np.ndarray, fps: float, position: int) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin (1, head_dim) of the DiT's temporal RoPE (frequencies ``w``, see RoPE) at an absolute
    frame index, with the angle reduced in float64 so it stays exact for arbitrarily long rollouts
    (web/main.js does the same)."""
    angle = (np.asarray(w, np.float64) * position / fps) % (2 * np.pi)
    angle = np.repeat(angle, 2)[None]
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


class DiTStep(nn.Module):
    """One diffusion-transformer forward on a single tiled latent frame against a fixed-size cache."""

    def __init__(self, model: MultiWrapperWorldModel):
        super().__init__()
        # A copy, so the patched attention forwards never reach the PyTorch model itself.
        self.dit = copy.deepcopy(model.world_model)
        _use_export_attention(self.dit)

    def forward(self, z_t, clean_past, a, tau, tau_delta, past_k, past_v, past_valid, rope_cos, rope_sin):
        # past_valid (n_ctx,) is 1 for filled cache slots; the new frame itself is always attended.
        valid = torch.cat([past_valid, torch.ones_like(past_valid[:1])])
        _StepInputs.key_mask = (valid - 1.0) * 1e4
        _StepInputs.rope = (rope_cos, rope_sin)

        # DiffusionTransformer.forward (patch_size 1, batch 1), except that the conditioning stays
        # (1, 1, 1, 1, d) and broadcasts in the adaptive LayerNorms: it is the same for every token
        # of the frame, so repeating it over (h, w) ran their gamma/beta projections 40x for nothing.
        dit = self.dit
        _, _, h, w, _ = z_t.shape
        seq = dit.latent_tokens_proj(z_t) + dit.past_proj(clean_past)
        tau_emb = dit.diffusion_time_embedding(tau) + dit.diffusion_time_embedding_delta(tau_delta)
        cond = a[:, :, None, None] + tau_emb
        rope_s = dit.spatial_rope(h, w, z_t.device)
        new_k, new_v = [], []
        for i, layer in enumerate(dit.transformer):
            seq, (k, v) = layer(seq, cond, spatial_rotary_emb=rope_s, return_kv=True,
                                kv_cache=(past_k[i], past_v[i]))
            new_k.append(k)
            new_v.append(v)
        return dit.head(seq), torch.stack(new_k), torch.stack(new_v)


class ActionStep(nn.Module):
    """Both players' keys for one latent -> the combined (1, 1, d) action token."""

    def __init__(self, model: MultiWrapperWorldModel):
        super().__init__()
        self.model = model

    def forward(self, keys, drop):
        # keys (p, atd, n_keys) in {0, 1}; drop (p,) = 1 replaces that player's keys by "unknown".
        actions = ActionTensors(self.model.config.actions, batch_size=keys.shape[0])
        actions.key_presses = keys.long()
        actions.mouse_movements = torch.zeros(*keys.shape[:2], 2)
        a_flat = self.model.single_world_model.action_encoder(actions, drop_mask=drop > 0.5)
        return self.model._combine_player_actions(a_flat[:, 1:])  # [:, 0] is the initial-action token


class _SingleFrameTimeAttention(nn.Module):
    """A decoder temporal attention applied to one frame: the softmax over a single key is 1, so it is
    just wo(v), and wo @ Wv folds into one matrix (no q/k projections, no attention)."""

    def __init__(self, attn):
        super().__init__()
        assert not attn.gating and not attn.gqa_enabled
        self.proj = nn.Linear(attn.dim, attn.dim, bias=False)
        self.proj.weight.data = attn.wo.weight @ attn.wqkv.weight[2 * attn.dim:]

    def forward(self, x, rotary_emb=None):
        return self.proj(x)


class Decode(nn.Module):
    """Per-player normalized latents (p, 1, h, w, c) -> frames (p, td, 3, H, W) in [0, 1]."""

    def __init__(self, model: MultiWrapperWorldModel):
        super().__init__()
        self.model = model
        self.decoder = copy.deepcopy(model.codec.decoder)  # the folding below must not touch the model
        for block in self.decoder.blocks:
            block.time_attn = _SingleFrameTimeAttention(block.time_attn)
        _use_export_attention(self.decoder)

    def forward(self, z):
        assert z.shape[1] == 1, "the folded temporal attention is only exact for one latent"
        z = self.model.unnormalize_tokens(rearrange(z, "b t h w c -> b t c h w"))
        return (self.decoder(z) * 0.5 + 0.5).clamp(0, 1)


def export(module: nn.Module, args: tuple, path: Path, input_names, output_names) -> None:
    program = torch.onnx.export(
        module, args, dynamo=True, input_names=input_names, output_names=output_names, opset_version=18
    )
    # No program.optimize(): its rewrites break the DiT step graph (max |diff| ~5 vs eager), and
    # onnxruntime optimizes the graph itself when the session is created.
    program.save(str(path))


def make_variant(src: Path, variant: str) -> Path:
    dst = src.with_name(src.name.replace("_fp32", f"_{variant}"))
    if variant == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16  # noqa: PLC0415

        onnx.save(convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))
    elif variant == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

        # The exporter's value_info trips the quantizer's shape inference; it is only a hint.
        model = onnx.load(str(src))
        del model.graph.value_info[:]
        quantize_dynamic(model, str(dst), op_types_to_quantize=["MatMul"], per_channel=True,
                         weight_type=QuantType.QInt8)
    elif variant == "int8safe":
        from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

        # int8 on everything also hits the rotary tables, and in the decoder the layers that draw the clock digits and
        # the score text. Those stay float here; 7-bit weights avoid overflow on CPUs without VNNI.
        model = onnx.load(str(src))
        del model.graph.value_info[:]
        dims = {i.name: list(i.dims) for i in model.graph.initializer}
        decoder = src.name.startswith("decoder")

        def safe(d: list[int]) -> bool:
            rotary = d[0] == d[1] and d[0] <= 48
            return not rotary and not (decoder and d in ([1024, 384], [384, 1536]))  # feed-forward output, to pixels
        nodes = [n.name for n in model.graph.node if n.op_type == "MatMul"
                 and any(i in dims and safe(dims[i]) for i in n.input)]
        quantize_dynamic(model, str(dst), op_types_to_quantize=["MatMul"], nodes_to_quantize=nodes, per_channel=True,
                         reduce_range=True, weight_type=QuantType.QInt8)
    elif variant == "q4":
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer  # noqa: PLC0415

        quant = MatMulNBitsQuantizer(onnx.load(str(src)), bits=4, block_size=32, is_symmetric=True)
        quant.process()
        quant.model.save_model_to_file(str(dst), use_external_data_format=False)
    return dst


class OrtRollout:
    """The browser's streaming loop (web/main.js mirrors this) on onnxruntime sessions."""

    def __init__(self, out_dir: Path, dit_variant: str, decoder_variant: str, meta: dict, threads: int = 0):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        load = lambda name: ort.InferenceSession(str(out_dir / name), opts, providers=["CPUExecutionProvider"])
        self.action = load("action.onnx")
        self.dit = load(f"dit_{dit_variant}.onnx")
        self.decoder = load(f"decoder_{decoder_variant}.onnx")
        self.meta = meta
        self.bos = np.array(meta["bos"], np.float32).reshape(meta["latent_shape"])
        self.a0 = np.array(meta["a0"], np.float32).reshape(1, 1, -1)
        self.dit_time = []

    def reset(self):
        m = self.meta
        self.past_k = np.zeros(m["cache_shape"], np.float32)
        self.past_v = np.zeros(m["cache_shape"], np.float32)
        self.past_valid = np.zeros(m["n_context_latents"], np.float32)
        self.n_frames = 0  # frames written to the cache so far = absolute index of the next frame

    def run_dit(self, z_t, clean_past, a, tau, tau_delta):
        t = time.perf_counter()
        out = self.dit.run(None, {
            "z_t": z_t[None, None], "clean_past": clean_past[None, None], "a": a,
            "tau": np.full((1, 1, 1, 1, 1), tau, np.float32),
            "tau_delta": np.full((1, 1, 1, 1, 1), tau_delta, np.float32),
            "past_k": self.past_k, "past_v": self.past_v, "past_valid": self.past_valid,
            **dict(zip(("rope_cos", "rope_sin"), temporal_rope(self.meta["rope_w"], self.meta["rope_fps"], self.n_frames))),
        })
        self.dit_time.append(time.perf_counter() - t)
        return out[0][0, 0], out[1], out[2]

    def append(self, k, v):
        # Slide the cache by one frame along its time axis (axis 3), newest frame last.
        self.past_k = np.concatenate([self.past_k[:, :, :, 1:], k], axis=3)
        self.past_v = np.concatenate([self.past_v[:, :, :, 1:], v], axis=3)
        self.past_valid = np.concatenate([self.past_valid[1:], np.ones(1, np.float32)])
        self.n_frames += 1

    def encode_action(self, keys, drop):
        return self.action.run(None, {"keys": keys.astype(np.float32), "drop": drop.astype(np.float32)})[0]

    def prefill(self, context, keys):
        """context (n_ctx, H, w, c) tiled latents; keys (p, n_frames, n_keys)."""
        self.reset()
        for i, z in enumerate(context):
            a = self.a0 if i == 0 else self.encode_action(keys[:, 2 * i - 1:2 * i + 1], np.zeros(2))
            past = self.bos if i == 0 else context[i - 1]
            _, k, v = self.run_dit(z, past, a, 1.0, 0.0)
            self.append(k, v)

    def step(self, past, a, noise, kv_noise, n_steps, noise_level, schedule_type):
        ts = build_inference_schedule(n_steps, torch.device("cpu"), schedule_type).tolist()
        x = noise.copy()
        for t0, t1 in zip(ts[:-1], ts[1:]):
            pred, k, v = self.run_dit(x, past, a, t0, t1 - t0)
            x = x + (t1 - t0) * pred
        if noise_level is not None:
            tau = 1 - noise_level
            _, k, v = self.run_dit(tau * x + (1 - tau) * kv_noise, past, a, tau, 0.0)
        self.append(k, v)
        return x

    def decode(self, z_tiled):
        z = z_tiled.reshape(2, 1, *self.meta["player_latent_shape"])  # tiled height = (p h)
        return self.decoder.run(None, {"z": z})[0]


@torch.no_grad()
def check_variant(model, out_dir, dit_variant, decoder_variant, meta, clip, cfg, threads, seed=None) -> dict:
    """Roll out the clip with onnxruntime, drawing the noise in the same order as
    MultiWrapperWorldModel.inference, and compare with the PyTorch rollout and the real game."""
    swm = model.single_world_model
    n_ctx = swm.n_context_latents
    z_gt = clip["z_tiled"][0].numpy()  # (T, H, w, c)
    keys = clip["keys"].numpy()
    torch.manual_seed(cfg["seed"] if seed is None else seed)
    noise = torch.randn(z_gt.shape).numpy()

    r = OrtRollout(out_dir, dit_variant, decoder_variant, meta, threads)
    r.prefill(z_gt[:n_ctx], keys)
    prefill_time = sum(r.dit_time)
    r.dit_time.clear()
    z = z_gt.copy()
    z[n_ctx:] = noise[n_ctx:]
    for j in range(n_ctx, len(z)):
        a = r.encode_action(keys[:, 2 * j - 1:2 * j + 1], np.zeros(2))
        kv_noise = torch.randn(z.shape[1:]).numpy()
        z[j] = r.step(z[j - 1], a, z[j], kv_noise, cfg["n_diffusion_steps"], cfg["noise_level"],
                      cfg["schedule_type"])
    t = time.perf_counter()
    video = np.stack([r.decode(zj) for zj in z], axis=1)  # (p, T, td, 3, H, W)
    decode_time = (time.perf_counter() - t) / len(z)

    video = torch.from_numpy(video).flatten(1, 2)
    ref = clip["ref_video"]
    c_pred, p_pred = puck_centroid(video)
    c_gt, p_gt = puck_centroid(clip["gt_video"])
    both = (p_pred & p_gt)[:, 2 * n_ctx:]
    puck_err = (c_pred - c_gt).norm(dim=-1)[:, 2 * n_ctx:][both].mean().item()
    return {
        "variant": f"{dit_variant} / {decoder_variant}" + ("" if seed is None else f", seed {seed}"),
        "dit_mb": (out_dir / f"dit_{dit_variant}.onnx").stat().st_size / 1e6,
        "decoder_mb": (out_dir / f"decoder_{decoder_variant}.onnx").stat().st_size / 1e6,
        "latent_mse_vs_torch": float(((z[n_ctx:] - clip["z_ref"][n_ctx:]) ** 2).mean()),
        "latent_mse_vs_gt": float(((z[n_ctx:] - z_gt[n_ctx:]) ** 2).mean()),
        "pixel_mae_vs_torch": (video - ref)[:, 2 * n_ctx:].abs().mean().item() * 255,
        "puck_err_px_vs_gt": puck_err,
        "dit_ms": 1000 * float(np.median(r.dit_time)),
        "decoder_ms": 1000 * decode_time,
        "prefill_s": prefill_time,
    }


def encode_clip(model, batch: VideoActionBatch, thin: int) -> tuple[VideoActionBatch, torch.Tensor, torch.Tensor]:
    """A recorded clip at the model's frame rate, its latents (p, T, h, w, c), and the keys (p, T * td, n_keys)."""
    swm = model.single_world_model
    if thin > 1:  # per kept frame, the keys held for most of the time until the next one (as wm/data/rounds.py)
        presses = batch.actions.key_presses
        presses = presses[:, :presses.shape[1] // thin * thin].unflatten(1, (-1, thin))
        actions = ActionTensors(model.config.actions, batch_size=len(presses))
        actions.key_presses = (2 * presses.sum(2) > thin).to(torch.int32)
        actions.mouse_movements = torch.zeros(*actions.key_presses.shape[:2], 2)
        batch = VideoActionBatch(video=batch.video[:, ::thin], actions=actions)
    pre = VideoActionBatch(video=batch.video.clone(), actions=batch.actions)
    swm.codec.preprocess_batch(pre)
    z = swm.encode_video(pre)
    return batch, z, batch.actions.key_presses[:, : z.shape[1] * swm.temporal_downsampling]


@torch.no_grad()
def match_start(model, data_root: str, thin: int, n_latents: int) -> dict:
    """The first latents of the first match under `data_root`, where the browser game starts: 0-0, counting down."""
    game = index_games(data_root)[0]
    n = n_latents * model.single_world_model.temporal_downsampling * thin
    clips = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in (game.path_p0, game.path_p1)]
    batch = collate_multiplayer_action([[(c["frames"][:n], c["actions_wasd"][:n]) for c in clips]], model.config.actions)
    _, z, keys = encode_clip(model, batch, thin)
    return {"latents": rearrange(z, "p t h w c -> t (p h) w c").flatten().tolist(), "n_latents": z.shape[1],
            "keys": keys.flatten().tolist(), "n_frames": keys.shape[1]}


@torch.no_grad()
def main(args):
    torch.set_num_threads(args.threads or torch.get_num_threads())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = MultiWrapperWorldModel.load_from_checkpoint(args.checkpoint, device="cpu").eval()
    swm = model.single_world_model
    if args.codec:  # e.g. a decoder trained further; only the drawing part may differ, or the latents would not fit
        codec = VideoCodec.load_from_checkpoint(args.codec, device="cpu")
        old, new = swm.codec.state_dict(), codec.state_dict()
        assert old.keys() == new.keys()
        changed = {k for k in old if not torch.equal(old[k], new[k])}
        assert all(k.startswith("decoder.") for k in changed), sorted(changed)[:5]
        swm.codec.load_state_dict(new)
        print(f"drawing part from {args.codec}: {len(changed)} tensors differ")
    dit = swm.world_model
    n_ctx, td = swm.n_context_latents, swm.temporal_downsampling
    n_layers, n_head = len(dit.transformer), dit.config.n_head
    H, w, c = dit.latent_height, dit.latent_width, swm.latent_dim
    head_dim = dit.config.hidden_dim // n_head
    cache_shape = [n_layers, H * w, n_head, n_ctx, head_dim]  # keys stored rotated, attention layout

    # One held-out game to compare the exported models on. The clip's start frame comes
    # from the stdlib `random` (num_workers=0, so the main process's).
    assert args.recorded_fps % model.config.video.fps == 0
    thin = args.recorded_fps // model.config.video.fps  # a 20 fps model sees every third recorded frame
    random.seed(args.seed)
    loader = create_multiplayer_loader(
        root_dir=args.data_root, clip_len=(model.config.n_context_frames + args.rollout_latents * td) * thin,
        batch_size=1, actions_config=model.config.actions, num_workers=0, shuffle=True, seed=args.seed,
    )
    batch, z_flat, keys = encode_clip(model, next(iter(loader)), thin)
    z_tiled = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=model.n_players)

    noise_level = None if args.noise_level < 0 else args.noise_level
    cfg = {"n_diffusion_steps": args.n_diffusion_steps, "noise_level": noise_level,
           "schedule_type": "linear_quadratic", "seed": 0}
    torch.manual_seed(cfg["seed"])
    ref = model.inference(VideoActionBatch(video=batch.video.clone(), actions=batch.actions),
                          config=types.SimpleNamespace(**cfg), progress_bar=False)
    clip = {
        "z_tiled": z_tiled, "keys": keys,
        "z_ref": rearrange(ref.z_t, "(b p) t h w c -> b t (p h) w c", p=model.n_players)[0].numpy(),
        "ref_video": swm.decode_to_video(ref.z_t).clamp(0, 1),
        "gt_video": swm.decode_to_video(z_flat).clamp(0, 1),
    }

    if not args.skip_export:
        export(ActionStep(model).eval(), (torch.zeros(2, td, 4), torch.zeros(2)),
               out_dir / "action.onnx", ["keys", "drop"], ["a"])
        # Distinct random example inputs: torch.export merges inputs that are the same tensor object
        # (passing one zeros tensor as both z_t and clean_past made the graph read z_t twice).
        lat = lambda: torch.randn(1, 1, H, w, c)
        tau = lambda: torch.rand(1, 1, 1, 1, 1)
        export(DiTStep(model).eval(),
               (lat(), lat(), torch.randn(1, 1, dit.config.hidden_dim), tau(), tau(),
                torch.randn(cache_shape), torch.randn(cache_shape), torch.ones(n_ctx),
                torch.randn(1, head_dim), torch.randn(1, head_dim)),
               out_dir / "dit_fp32.onnx",
               ["z_t", "clean_past", "a", "tau", "tau_delta", "past_k", "past_v", "past_valid",
                "rope_cos", "rope_sin"],
               ["pred_v", "new_k", "new_v"])
        for views, suffix in ((model.n_players, ""), (1, "_1p")):
            export(Decode(model).eval(), (torch.zeros(views, 1, H // model.n_players, w, c),),
                   out_dir / f"decoder_fp32{suffix}.onnx", ["z"], ["frames"])
        for variant in [v for v in args.variants if v != "fp32"]:
            for name in ("dit_fp32.onnx", "decoder_fp32.onnx", "decoder_fp32_1p.onnx"):
                make_variant(out_dir / name, variant)

    # Everything the browser needs besides the graphs.
    # The initial-action token (the action of latent 0, which has no preceding keys), combined.
    a_flat0 = swm.action_encoder(_keys_only(model, model.n_players, td))
    meta = {
        "n_context_latents": n_ctx, "temporal_downsampling": td, "n_players": model.n_players,
        "latent_shape": [H, w, c], "player_latent_shape": [H // model.n_players, w, c],
        "cache_shape": cache_shape, "frame_shape": [3, *clip["ref_video"].shape[-2:]],
        "rope_w": dit.rope.w.tolist(), "rope_fps": dit.rope.fps,
        "valid_keys": list(model.config.actions.valid_keys),
        "bos": swm.bos.flatten().tolist(),
        "a0": model._combine_player_actions(a_flat0[:, :1]).flatten().tolist(),
        "dit_variants": sorted(f.stem.removeprefix("dit_") for f in out_dir.glob("dit_*.onnx")),
        "decoder_variants": sorted(f.stem.removeprefix("decoder_") for f in out_dir.glob("decoder_*.onnx")),
        "fps": model.config.video.fps,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    (out_dir / "context.json").write_text(json.dumps(match_start(model, args.data_root, thin, args.start_latents)))

    print(f"rollout: {args.rollout_latents} latents after {n_ctx} context latents, "
          f"{cfg['n_diffusion_steps']} steps, noise_level={cfg['noise_level']}")
    results = [check_variant(model, out_dir, v, v, meta, clip, cfg, args.threads) for v in args.variants]
    # The browser's default pairing: int8 DiT (fastest on wasm) with the 4-bit decoder (smallest).
    if {"int8", "q4"} <= set(args.variants):
        results.append(check_variant(model, out_dir, "int8", "q4", meta, clip, cfg, args.threads))
    # How far two fp32 rollouts with different noise drift apart: the scale to judge the variants by.
    results.append(check_variant(model, out_dir, "fp32", "fp32", meta, clip, cfg, args.threads, seed=1))
    for r in results:
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    (out_dir / f"parity_steps{args.n_diffusion_steps}_noise{noise_level}.json").write_text(json.dumps(results, indent=1))


def _keys_only(model, n_players, td) -> ActionTensors:
    actions = ActionTensors(model.config.actions, batch_size=n_players)
    actions.key_presses = torch.zeros(n_players, td, len(model.config.actions.valid_keys), dtype=torch.long)
    actions.mouse_movements = torch.zeros(n_players, td, 2)
    return actions


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/world_model/world_model.pt")
    ap.add_argument("--codec", type=str, default=None, help="take the drawing part (decoder) from this codec instead")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--recorded-fps", type=int, default=60, help="frame rate of the games in --data-root")
    ap.add_argument("--data-root", type=str, required=True, help="held-out games; the browser game starts like the first one")
    ap.add_argument("--start-latents", type=int, default=4, help="recorded latents the browser game starts from")
    ap.add_argument("--out-dir", type=str, default="runs/onnx_web")
    ap.add_argument("--rollout-latents", type=int, default=30)
    ap.add_argument("--n-diffusion-steps", type=int, default=10)
    ap.add_argument("--noise-level", type=float, default=0.2,
                    help="negative = None: cache the frame from the last diffusion step (one call fewer)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="onnxruntime/torch CPU threads, 0 = all")
    ap.add_argument("--skip-export", action="store_true", help="only rerun the parity check")
    main(ap.parse_args())
