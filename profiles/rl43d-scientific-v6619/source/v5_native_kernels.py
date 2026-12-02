"""Pinned native Qwen3.5 kernel checks for the complete Colab experiment.

This module does not import Unsloth or attach adapters.  It validates the actual
Transformers dispatch closures, then (when requested) exercises chunk prefill,
cached recurrent decode and causal convolution on small BF16 CUDA tensors.
No official model weights are downloaded by this preflight.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time


SCHEMA = "rl43d-native-kernel-preflight-v1"
FLA_CORE_VERSION = "0.6.0"
TRANSFORMERS_VERSION = "5.17.0"
PINNED_DEPENDENCIES = ("fla-core==0.6.0", "einops==0.8.2")
KERNELS = {
    "chunk_prefill": ("torch_chunk_gated_delta_rule", "fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    "cached_decode": ("torch_recurrent_gated_delta_rule", "fla.ops.gated_delta_rule", "fused_recurrent_gated_delta_rule"),
    "causal_prefill": ("causal_conv1d_fn", "causal_conv1d", "causal_conv1d_fn"),
    "causal_update": ("causal_conv1d_update", "causal_conv1d", "causal_conv1d_update"),
}


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Required native inference dependency is absent: " + name) from exc


def _identity(function):
    return {
        "module": str(getattr(function, "__module__", type(function).__module__)),
        "name": str(getattr(function, "__qualname__", getattr(function, "__name__", type(function).__name__))),
    }


def _assert_selected_implementation(wrapped, expected, label):
    """Read the pinned Transformers wrapper without modifying its dispatch.

    Availability of `fla` alone is insufficient: Transformers may already have
    frozen the reference fallback during an earlier import.  In 5.17.0 the
    package-selection wrapper closes over `implementation` and
    `is_new_implementation`.  Refuse an unknown or reference path.
    """
    current = wrapped
    seen = set()
    for depth in range(12):
        if id(current) in seen:
            break
        seen.add(id(current))
        if inspect.isfunction(current):
            closure = inspect.getclosurevars(current).nonlocals
            if "implementation" in closure and "is_new_implementation" in closure:
                selected = closure["implementation"]
                if closure["is_new_implementation"] is not True or selected is not expected:
                    raise RuntimeError(
                        "Native " + label + " is bound to a reference or unexpected implementation. "
                        "A fresh plain-Transformers process with the pinned FLA and causal-convolution packages is required."
                    )
                return {"verified": True, "wrapper_depth": depth, "implementation": _identity(selected)}
        current = getattr(current, "__wrapped__", None)
        if current is None:
            break
    raise RuntimeError("Cannot verify the selected native " + label + " kernel in pinned Transformers dispatch.")


def _bindings():
    if any(name == "unsloth" or name.startswith("unsloth.") for name in sys.modules):
        raise RuntimeError("Native kernel verification must run in a fresh process without Unsloth imported.")
    versions = {name: _version(name) for name in ("transformers", "fla-core", "einops", "torch", "triton", "causal-conv1d")}
    if versions["transformers"] != TRANSFORMERS_VERSION or versions["fla-core"] != FLA_CORE_VERSION:
        raise RuntimeError("Native kernels require transformers==5.17.0 and fla-core==0.6.0; observed " + json.dumps(versions, sort_keys=True))

    # Use the locally installed pinned kernels; do not resolve an unpinned Hub
    # kernel.  No model is kernelized or patched by this module.
    os.environ["USE_HUB_KERNELS"] = "0"
    implementations = {}
    for label, (_, module_name, function_name) in KERNELS.items():
        module = importlib.import_module(module_name)
        implementation = getattr(module, function_name, None)
        if not callable(implementation):
            raise RuntimeError("Required optimized operation is not callable: " + module_name + "." + function_name)
        implementations[label] = implementation
    native = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    evidence = {}
    functions = {}
    for label, (native_name, _, _) in KERNELS.items():
        function = getattr(native, native_name, None)
        if not callable(function):
            raise RuntimeError("Pinned native Qwen3.5 operation is absent: " + native_name)
        evidence[label] = _assert_selected_implementation(function, implementations[label], label)
        functions[label] = function
    result = {
        "schema": SCHEMA,
        "bindings_verified": True,
        "gpu_execution_performed": False,
        "packages": versions,
        "operations": evidence,
        "hub_kernel_downloads_requested": False,
        "unsloth_imported": False,
        "scope": "Selected local native kernel identities; numerical GPU execution is a separate check.",
    }
    return functions, result


def require_native_kernels():
    """Fail before loading large weights if native dispatch would be slow."""
    _, evidence = _bindings()
    print("[kernels] Native Transformers uses pinned FLA chunk/recurrent and causal-convolution kernels.", flush=True)
    return evidence


def _compare(torch, actual, expected, label, *, relative_tolerance=.06, absolute_tolerance=.08):
    if actual is None or expected is None or tuple(actual.shape) != tuple(expected.shape):
        raise RuntimeError(label + " returned an invalid shape or absent recurrent state.")
    actual = actual.detach().float()
    expected = expected.detach().float()
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise RuntimeError(label + " produced a nonfinite numerical probe.")
    difference = actual - expected
    reference_rms = float(expected.square().mean().sqrt().item())
    rmse = float(difference.square().mean().sqrt().item())
    relative_rmse = rmse / max(reference_rms, 1e-7)
    maximum = float(difference.abs().max().item())
    if relative_rmse > relative_tolerance or maximum > absolute_tolerance:
        raise RuntimeError(label + " failed numerical parity: relative_rmse=" + str(relative_rmse) + ", max_abs=" + str(maximum))
    return {
        "verified": True, "shape": list(actual.shape), "relative_rmse": relative_rmse,
        "max_abs_error": maximum, "maximum_relative_rmse": relative_tolerance,
        "maximum_absolute_error": absolute_tolerance,
    }


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_native_kernel_preflight(output_path=None):
    """Exercise native-routed CUDA kernels using bounded synthetic inputs.

    The reference recurrent function is the undecorated implementation shipped
    in the pinned Transformers version.  Every optimized call goes through the
    same wrapper used by the native Qwen3.5 model, including a cached-state step.
    """
    started = time.perf_counter()
    functions, evidence = _bindings()
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The native kernel preflight requires a BF16-capable CUDA GPU.")
    device = torch.cuda.current_device()
    evidence.update(gpu=str(torch.cuda.get_device_name(device)), cuda=str(torch.version.cuda),
                    device_capability=list(torch.cuda.get_device_capability(device)))
    checks = {}
    print("[kernels] Compiling and checking native BF16 prefill and cached decode; first-use compilation may take several minutes.", flush=True)
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=[device]):
            torch.manual_seed(3407)
            # Match the pinned 9B model's 128-wide linear-attention heads while
            # keeping batch/head counts small enough for a cheap setup probe.
            shape = (2, 64, 2, 128)
            q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
            gate = -torch.rand(shape[:-1], device="cuda", dtype=torch.float32) * .1
            beta = torch.rand(shape[:-1], device="cuda", dtype=torch.bfloat16)
            state = torch.randn((2, 2, 128, 128), device="cuda", dtype=torch.float32) * .01
            reference = inspect.unwrap(functions["cached_decode"])
            kwargs = dict(g=gate, beta=beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
            actual, actual_state = functions["chunk_prefill"](q, k, v, initial_state=state.clone(), **kwargs)
            expected, expected_state = reference(q, k, v, initial_state=state.clone(), **kwargs)
            checks["chunk_output"] = _compare(torch, actual, expected, "FLA chunk prefill output")
            checks["chunk_state"] = _compare(torch, actual_state, expected_state, "FLA chunk prefill state")
            print("[kernels] Native chunk prefill passed; checking the cached one-token recurrent path.", flush=True)

            qs, ks, vs = [torch.randn((2, 1, 2, 128), device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
            gs = -torch.rand((2, 1, 2), device="cuda", dtype=torch.float32) * .1
            bs = torch.rand((2, 1, 2), device="cuda", dtype=torch.bfloat16)
            step_kwargs = dict(g=gs, beta=bs, output_final_state=True, use_qk_l2norm_in_kernel=True)
            actual, final = functions["cached_decode"](qs, ks, vs, initial_state=actual_state.clone(), **step_kwargs)
            expected, final_reference = reference(qs, ks, vs, initial_state=actual_state.clone(), **step_kwargs)
            checks["cached_decode_output"] = _compare(torch, actual, expected, "FLA cached decode output")
            checks["cached_decode_state"] = _compare(torch, final, final_reference, "FLA cached decode state")

            x = torch.randn((2, 128, 64), device="cuda", dtype=torch.bfloat16) * .2
            weight = torch.randn((128, 4), device="cuda", dtype=torch.bfloat16) * .2
            actual = functions["causal_prefill"](x, weight, activation="silu")
            expected = torch.nn.functional.silu(torch.nn.functional.conv1d(x.float(), weight.float().unsqueeze(1), padding=3, groups=128)[:, :, :64])
            checks["causal_prefill"] = _compare(torch, actual, expected, "Causal convolution prefill")
            conv_state = x[:, :, -4:].contiguous()
            next_x = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16) * .2
            actual_state_conv = conv_state.clone()
            actual = functions["causal_update"](next_x, actual_state_conv, weight, activation="silu")
            expected_window = torch.cat((conv_state[:, :, 1:], next_x.unsqueeze(-1)), dim=-1)
            expected = torch.nn.functional.silu((expected_window.float() * weight.float().unsqueeze(0)).sum(dim=-1))
            checks["causal_update"] = _compare(torch, actual, expected, "Causal convolution cached update")
            checks["causal_update_state"] = _compare(torch, actual_state_conv, expected_window, "Causal convolution cached state", relative_tolerance=0., absolute_tolerance=0.)

            # Test PyTorch's A100-capable Flash SDPA explicitly.  This establishes
            # availability, not that every future shape/mask will select it.
            from torch.nn.attention import SDPBackend, sdpa_kernel
            aq, ak, av = [torch.randn((2, 2, 64, 256), device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                flash = torch.nn.functional.scaled_dot_product_attention(aq, ak, av, is_causal=True)
            with sdpa_kernel(SDPBackend.MATH):
                math_result = torch.nn.functional.scaled_dot_product_attention(aq, ak, av, is_causal=True)
            checks["flash_sdpa_available"] = _compare(torch, flash, math_result, "PyTorch Flash SDPA")
            torch.cuda.synchronize(device)
        evidence.update(status="passed", verified=True, gpu_execution_performed=True,
                        checks=checks, elapsed_seconds=time.perf_counter()-started,
                        synthetic_prefill_tokens=64, synthetic_cached_decode_tokens=1,
                        official_model_weights_loaded=False, production_throughput_measured=False,
                        full_context_execution=False,
                        scope="Synthetic BF16 CUDA kernels through native Transformers dispatch; no official model or production throughput claim.")
        if output_path is not None:
            _write(output_path, evidence)
        print("[kernels] Native FLA prefill, recurrent decode, causal convolution and Flash SDPA checks passed.", flush=True)
        return evidence
    finally:
        # The probe normally runs in its own short-lived process.  Do not alter
        # model memory, package dispatch, or any scientific sampling settings.
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run_native_kernel_preflight(args.output)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    except Exception as exc:
        _write(args.output, {"schema": SCHEMA, "status": "failed", "verified": False,
                           "error_type": type(exc).__name__, "error": str(exc),
                           "scope": "Native kernel preflight failed; training was not started by this check."})
        raise
