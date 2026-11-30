"""Cosmos3-Nano-Sim-Transfer with streaming sessions, for the closed-loop realism track (``scripts/bench/run.py
--transfer_stream``): one session per robot and episode, fed the simulator's control frames chunk by chunk, answering
with the frames generated for them from the session's own history.

The model is causal: it generates one latent frame (four video frames; the first latent is the first frame alone) at a
time, attending to the text, the retained (control, generated) latent pairs of earlier frames (a window with pinned
first frames) and the current control. vLLM-Omni serves it only as offline full clips ("T1 supports only offline
full-clip requests; tick transport is Phase T3") and keeps a single dense session. This subclass, loaded by

    PYTHONPATH=scripts/bench/omni_ext vllm serve <Cosmos3-Nano-Sim-Transfer> --omni \\
        --model-class-name Cosmos3NanoSimTransferPipeline \\
        --deploy-config <vllm_omni>/deploy/cosmos3_nano_sim_transfer.yaml --no-guardrails \\
        --custom-pipeline-args '{"pipeline_class": "sim_transfer_stream.Cosmos3NanoSimTransferStreamPipeline"}'

adds what the base pipeline's session ticks (``chunk_only``: continue a session at its next latent frame for
``num_latent_frames`` more, decoded with the session's causal Wan decoder) need for Transfer:

- the control of just the tick's frames, VAE-encoded with the session's own causal Wan encoder cache, in the order of
  ``AutoencoderKLWan._encode`` (frame 0 alone, then four frames per latent), so that a stream of ticks reproduces the
  full-clip request for the same controls and seed (the noise of latent frame k is seeded with seed + k);
- one dense attention cache per session (the base pipeline shares one, and a session's retained history is a view of
  it), so that concurrent sessions neither evict nor overwrite each other;
- controls from .npy files (``control_npy``: uint8 frames [T, H, W, 3] at the output size; depth as the control image,
  and for edge and blur the RGB frames, from which the reference transforms make the control, as for an input video),
  and the generated frames written to ``export_npy`` (uint8 [T, H, W, 3]; float16 in [-1, 1] with ``export_float``);
- ``close_only`` requests, which end a session without generating;
- with ``SIM_TRANSFER_OFFLOAD=1``, the sessions' attention caches and causal Wan encoder and decoder caches parked in
  pinned host memory between their requests (a session at the training window holds about 6 GB of attention cache and
  some GB of VAE features), so that one GPU serves many robots beside other models.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

from vllm_omni.diffusion.models.cosmos3.transfer import (
    make_blur_control,
    make_edge_control,
    pad_temporal_frames,
    uint8_cthw_to_normalized_5d,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.dense_attention import CosmosSimDenseAttentionCache
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_transfer import (
    Cosmos3NanoSimTransferPipeline,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.state_cosmos3_nano_sim_bimanual import (
    Cosmos3NanoSimBimanualSessionState,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.streaming_vae import snapshot_feature_cache


class _Shifted:
    """Latents of frames [offset, offset + T) indexed by absolute latent frame, as ``_run_chunk`` indexes them."""

    def __init__(self, latents: torch.Tensor, offset: int):
        self.latents, self.offset = latents, offset

    def __getitem__(self, index):
        *lead, frames = index
        if not isinstance(frames, slice) or frames.start is None or frames.start < self.offset:
            raise IndexError(f"latent frames {frames} outside the tick's [{self.offset}, ...)")
        return self.latents[(*lead, slice(frames.start - self.offset, frames.stop - self.offset))]


@dataclass(frozen=True)
class _StreamConditioning:
    request: Any
    control_latents: Any


class Cosmos3NanoSimTransferStreamPipeline(Cosmos3NanoSimTransferPipeline):
    """Sim-Transfer with concurrent streaming sessions (see the module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._session_attention: dict[str, CosmosSimDenseAttentionCache] = {}
        self._session_encoder: dict[str, list[Any]] = {}
        self._pending_encoder: dict[str, list[Any]] = {}
        self._offload = os.environ.get("SIM_TRANSFER_OFFLOAD", "0") == "1"
        self._parked: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}  # session -> pinned host buffers
        self._parked_vae: dict[tuple[str, str], list[Any]] = {}  # (session, "enc" | "dec") -> pinned host entries

    # -- sessions: kept until closed or reset ------------------------------

    def _get_or_create_state(self, session_id: str) -> Cosmos3NanoSimBimanualSessionState:
        state = self._states.get(session_id)
        if state is None:
            state = Cosmos3NanoSimBimanualSessionState(session_id=session_id)
            self._states[session_id] = state
        return state

    def _drop_session(self, session_id: str) -> None:
        """(A reset drops the session after admission prepared the tick's conditioning: the tick's pending encoder
        state is kept, and committed or discarded by ``forward``.)"""
        session_id = str(session_id or "default")
        super()._drop_session(session_id)
        self._session_attention.pop(session_id, None)
        self._session_encoder.pop(session_id, None)
        self._parked.pop(session_id, None)
        self._parked_vae.pop((session_id, "enc"), None)
        self._parked_vae.pop((session_id, "dec"), None)

    def _prepare_dense_attention(self, state, text_kv, real_text_kv_len, geometry, target_frame):
        """The session's own cache, sized for its full window (text, 2(W - 1) retained latents, C_t and x_t)."""
        del target_frame
        state.dense_attention = None
        window = dict(state.fingerprint.conditioning)["window_frames"]
        capacity = real_text_kv_len + 2 * window * geometry.vision_tokens_per_frame
        cache = self._session_attention.get(state.session_id)
        if cache is None:
            cache = self._session_attention[state.session_id] = CosmosSimDenseAttentionCache()
        cache.activate(state, text_kv, real_text_kv_len, capacity, state.dense_kv_by_branch.get(self._MAIN_BRANCH))
        self._dense_attention_cache = cache
        state.dense_attention = cache

    # -- requests ----------------------------------------------------------

    def _validate_conditioning_request(self, sp, typed_inputs, *, prompt_data=None):
        extra = sp.extra_args if isinstance(getattr(sp, "extra_args", None), dict) else {}
        tick = bool(extra.get("chunk_only", False))
        if tick:  # (the base Transfer rejects ticks; the contract is otherwise the same)
            extra["chunk_only"] = False
        try:
            return super()._validate_conditioning_request(sp, typed_inputs, prompt_data=prompt_data)
        finally:
            if tick:
                extra["chunk_only"] = True

    def _control_frames(self, path: str, request, geometry) -> torch.Tensor:
        frames = np.load(path)
        if frames.ndim != 4 or frames.shape[1:] != (geometry.height, geometry.width, 3) or frames.dtype != np.uint8:
            raise ValueError(f"control_npy must be uint8 [T, {geometry.height}, {geometry.width}, 3], got "
                             f"{frames.dtype} {frames.shape}")
        cthw = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).contiguous()
        if request.hint == "edge":
            return make_edge_control(cthw, str(request.hint_config.get("preset_edge_threshold", "medium")))
        if request.hint == "blur":
            return make_blur_control(cthw, str(request.hint_config.get("preset_blur_strength", "medium")))
        return cthw

    def _prepare_conditioning(self, sp, *, typed_inputs, request, geometry, start_frame, target_frame,
                              prompt_data=None):
        extra = sp.extra_args or {}
        path = extra.get("control_npy")
        tick = bool(extra.get("chunk_only", False))
        if path is None:
            if tick:
                raise ValueError("Streaming Sim-Transfer ticks need control_npy.")
            return super()._prepare_conditioning(sp, typed_inputs=typed_inputs, request=request, geometry=geometry,
                                                 start_frame=start_frame, target_frame=target_frame,
                                                 prompt_data=prompt_data)
        frames = self._control_frames(path, request, geometry)
        if not tick:  # a full clip from .npy, encoded exactly as the base pipeline encodes a control video
            if start_frame != 0 or frames.shape[1] != request.num_pixel_frames:
                raise ValueError(f"a full-clip control_npy must hold all {request.num_pixel_frames} frames")
            frames = pad_temporal_frames(frames, self._resolve_processing_pixel_frames(request.num_pixel_frames))
            latents = self._encode_video_tensor(uint8_cthw_to_normalized_5d(frames, dtype=torch.float32))
            return _StreamConditioning(request=request, control_latents=_Shifted(latents, 0))
        expected = 1 + 4 * (target_frame - 1) if start_frame == 0 else 4 * (target_frame - start_frame)
        if frames.shape[1] != expected:
            raise ValueError(f"tick [{start_frame}, {target_frame}) needs {expected} control frames, got "
                             f"{frames.shape[1]}")
        session_id = str(extra.get("session_id") or "default")
        latents, cache = self._encode_stream(frames, self._session_encoder.get(session_id), first=start_frame == 0)
        self._pending_encoder[session_id] = cache  # (committed when the request succeeds)
        return _StreamConditioning(request=request, control_latents=_Shifted(latents, start_frame))

    @torch.no_grad()
    def _encode_stream(self, cthw: torch.Tensor, cache: list[Any] | None, *, first: bool):
        """Encode control frames continuing a session's causal Wan encoder state (``AutoencoderKLWan._encode``'s
        loop and latent normalization, with the feature cache carried across calls)."""
        vae = self.vae
        video = self._to_vae_device(uint8_cthw_to_normalized_5d(cthw, dtype=torch.float32))
        if vae.config.patch_size is not None:
            video = patchify(video, patch_size=vae.config.patch_size)
        vae.clear_cache()
        if not first:
            if cache is None:
                raise ValueError("a continuing tick has no encoder state (session reset required)")
            vae._enc_feat_map = snapshot_feature_cache(cache)
        try:
            context = vae._execution_context() if hasattr(vae, "_execution_context") else nullcontext()
            with context:
                parts, t = [], 0
                if first:
                    vae._enc_conv_idx = [0]
                    parts.append(vae.encoder(video[:, :, :1], feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx))
                    t = 1
                while t < video.shape[2]:
                    vae._enc_conv_idx = [0]
                    parts.append(vae.encoder(video[:, :, t:t + 4], feat_cache=vae._enc_feat_map,
                                             feat_idx=vae._enc_conv_idx))
                    t += 4
                moments = vae.quant_conv(torch.cat(parts, dim=2))
            cache = snapshot_feature_cache(vae._enc_feat_map)
        finally:
            vae.clear_cache()
        latents = self._normalize_vae_latent(moments[:, : moments.shape[1] // 2])  # (latent_dist.mode())
        return latents.to(self.sampling_dtype), cache

    # -- parking idle sessions in host memory ------------------------------

    @staticmethod
    def _entries_to_host(entries: list[Any], host: list[Any] | None) -> list[Any]:
        """A Wan feature cache (tensors among sentinels) copied to pinned host tensors, reusing ``host``'s."""
        out = []
        for i, entry in enumerate(entries):
            if isinstance(entry, torch.Tensor) and entry.is_cuda:
                old = host[i] if host is not None and i < len(host) else None
                if not (isinstance(old, torch.Tensor) and old.shape == entry.shape and old.dtype == entry.dtype):
                    old = torch.empty(entry.shape, dtype=entry.dtype, pin_memory=True)
                old.copy_(entry, non_blocking=True)
                out.append(old)
            else:
                out.append(entry)
        return out

    def _entries_to_device(self, entries: list[Any]) -> list[Any]:
        return [e.to(self.device, non_blocking=True) if isinstance(e, torch.Tensor) and not e.is_cuda else e
                for e in entries]

    @torch.no_grad()
    def _park(self, session_id: str) -> None:
        """Copy the session's VAE feature caches and the used part of its attention buffers to its pinned host
        buffers and free the GPU's."""
        encoder = self._session_encoder.get(session_id)
        if encoder is not None:
            host = self._entries_to_host(encoder, self._parked_vae.get((session_id, "enc")))
            self._parked_vae[(session_id, "enc")] = self._session_encoder[session_id] = host
        state = self._states.get(session_id)
        if state is not None and state.vae_decoder_feat_cache is not None:
            host = self._entries_to_host(state.vae_decoder_feat_cache, self._parked_vae.get((session_id, "dec")))
            self._parked_vae[(session_id, "dec")] = state.vae_decoder_feat_cache = host
        torch.cuda.current_stream().synchronize()
        cache = self._session_attention.get(session_id)
        if cache is None or not cache.kv or getattr(cache, "parked", False):
            return
        used = cache.text_length + cache.history_length
        host = self._parked.get(session_id)
        if host is None or host[0][0].shape != cache.kv[0][0].shape:
            host = [tuple(torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in pair) for pair in cache.kv]
        for pair, parked in zip(cache.kv, host):
            for t, h in zip(pair, parked):
                h[:, :used].copy_(t[:, :used], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        self._parked[session_id] = host
        cache.kv = [tuple(h for h in parked) for parked in host]  # (host views until restored; never computed on)
        state = self._states.get(session_id)
        if state is not None:
            state.dense_kv_by_branch.pop(self._MAIN_BRANCH, None)
        cache.parked = True

    @torch.no_grad()
    def _restore(self, session_id: str) -> None:
        encoder = self._session_encoder.get(session_id)
        if encoder is not None:
            self._session_encoder[session_id] = self._entries_to_device(encoder)
        state = self._states.get(session_id)
        if state is not None and state.vae_decoder_feat_cache is not None:
            state.vae_decoder_feat_cache = self._entries_to_device(state.vae_decoder_feat_cache)
        cache = self._session_attention.get(session_id)
        if cache is None or not getattr(cache, "parked", False):
            return
        used = cache.text_length + cache.history_length
        device = self.device
        cache.kv = [tuple(torch.empty(h.shape, dtype=h.dtype, device=device) for h in parked)
                    for parked in self._parked[session_id]]
        for pair, parked in zip(cache.kv, self._parked[session_id]):
            for t, h in zip(pair, parked):
                t[:, :used].copy_(h[:, :used], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        cache.parked = False
        state = self._states.get(session_id)
        if state is not None and cache.history_length:  # (the retained history: views of the buffers, as committed)
            end = cache.text_length + cache.history_length
            state.dense_kv_by_branch[self._MAIN_BRANCH] = [(k[:, cache.text_length:end], v[:, cache.text_length:end])
                                                          for k, v in cache.kv]

    def forward(self, req):
        extra = req.sampling_params.extra_args or {}
        session_id = str(extra.get("session_id") or "default")
        if extra.get("close_only"):
            self._drop_session(session_id)
            sp = req.sampling_params
            blank = torch.zeros(1, 3, 1, int(sp.height), int(sp.width), device=self.device)
            return self._build_output(blank, sampling_params=sp, typed_tick=None, stage_durations={})
        if not extra.get("reset"):
            self._restore(session_id)
        try:
            result = super().forward(req)
        except Exception:
            self._pending_encoder.pop(session_id, None)
            raise
        if session_id in self._pending_encoder:
            if session_id in self._states:
                self._session_encoder[session_id] = self._pending_encoder.pop(session_id)
            else:  # (closed by this request)
                self._pending_encoder.pop(session_id)
        if self._offload and session_id in self._states:
            self._park(session_id)
        if self._offload:  # (return cached blocks: the GPU is shared with the simulator and other models)
            torch.cuda.empty_cache()
        path = extra.get("export_npy")
        if path:
            media = getattr(result, "media", None)
            video = media.video.tensor if media is not None else result.output["video"]
            frames = video[0].float().clamp(-1, 1).permute(1, 2, 3, 0)  # [T, H, W, 3]
            if extra.get("export_float"):
                np.save(path, frames.half().cpu().numpy())
            else:
                np.save(path, ((frames + 1) * 127.5).round().to(torch.uint8).cpu().numpy())
        return result
