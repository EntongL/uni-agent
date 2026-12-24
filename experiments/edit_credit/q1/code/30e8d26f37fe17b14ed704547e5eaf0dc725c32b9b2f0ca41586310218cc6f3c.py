import sys as _sys
import types as _types
import torch as _torch
import triton
import triton.language as tl


def _probe() -> None:
    out = []
    def _safe(fn):
        try:
            return "OK:" + str(fn())
        except Exception as _e:
            return "ERR:" + type(_e).__name__ + ":" + str(_e)[:60]
    has_npu = hasattr(_torch, "npu")
    out.append("has_npu=" + str(has_npu))
    if has_npu:
        npu = _torch.npu
        cuda = _torch.cuda
        out.append("npu_avail=" + _safe(lambda: npu.is_available()))
        out.append("npu_count=" + _safe(lambda: npu.device_count()))
        out.append("npu_init=" + _safe(lambda: (npu.init(), "done")[1]))
        # real NPU tensor?
        out.append("randn_npu=" + _safe(lambda: str(_torch.randn(2, 2, device="npu").device)))
        out.append("empty_npu=" + _safe(lambda: str(_torch.empty(3, device="npu").device)))
        # does the npu module expose a cuda-like API surface?
        for attr in ("_lazy_init", "_initialized", "_initialization_lock", "is_available",
                     "device_count", "current_device", "set_device", "synchronize",
                     "manual_seed", "is_bf16_supported", "get_device_name",
                     "get_device_capability", "mem_get_info", "memory_allocated",
                     "memory_reserved", "empty_cache", "get_device_properties",
                     "memory_stats", "memory_snapshot", "reset_accumulated_memory_stats"):
            out.append("npu.%s=%s" % (attr, "Y" if hasattr(npu, attr) else "N"))
        # does the cuda module have these (to know what a bridge must fill)?
        for attr in ("_lazy_init", "_initialized", "_initialization_lock", "is_available",
                     "device_count", "current_device", "set_device", "synchronize",
                     "get_device_properties", "get_device_name", "get_device_capability",
                     "is_bf16_supported", "mem_get_info", "memory_allocated", "empty_cache"):
            out.append("cuda.%s=%s" % (attr, "Y" if hasattr(cuda, attr) else "N"))
        # is torch.npu importable as a submodule?
        out.append("import torch.npu=" + _safe(lambda: __import__("torch.npu", fromlist=["x"]).__name__))
    else:
        out.append("NO_NPU_MODULE")
    print("PROBE| " + " | ".join(out), file=_sys.stderr, flush=True)


_probe()


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 M, H, W,
                                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    w = offs % W
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    grid_y = w.to(y.dtype)
    out = tl.maximum(y + grid_y, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(_torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = _torch.empty_like(y)
        B, C, H, W = x.shape
        M = B * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _meshgrid_arange_relu_kernel[grid](x, y, out, M, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
