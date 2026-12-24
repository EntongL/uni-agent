import sys as _sys
import torch as _torch
import triton
import triton.language as tl


def _probe() -> None:
    import traceback as _tb
    out = []
    def _safe(fn):
        try:
            return "OK:%s" % (fn(),)
        except Exception as _e:
            return "ERR:%s" % type(_e).__name__
    out.append("ver=" + str(_torch.__version__))
    out.append("cuda_avail=" + _safe(lambda: str(_torch.cuda.is_available())))
    out.append("cuda_count=" + _safe(lambda: str(_torch.cuda.device_count())))
    out.append("has_npu=" + str(hasattr(_torch, "npu")))
    out.append("npu_avail=" + _safe(lambda: str(_torch.npu.is_available())))
    out.append("npu_count=" + _safe(lambda: str(_torch.npu.device_count())))
    out.append("cuda_is_builtin=" + _safe(lambda: str(_torch.cuda.is_builtin())))
    out.append("dev_cuda=" + _safe(lambda: str(_torch.device("cuda"))))
    out.append("randn_cuda=" + _safe(lambda: str(_torch.randn(2, 2, device="cuda").device)))
    out.append("randn_npu=" + _safe(lambda: str(_torch.randn(2, 2, device="npu").device)))
    out.append("cuda_init=" + _safe(lambda: str(_torch.cuda.init())))
    out.append("cuda_current=" + _safe(lambda: str(_torch.cuda.current_device())))
    out.append("cuda_setdev=" + _safe(lambda: (_torch.cuda.set_device(0), "done")[1]))
    out.append("cuda_setdev_int=" + _safe(lambda: (_torch.cuda.set_device(0), "done")[1]))
    try:
        _torch.cuda._lazy_init()
        out.append("lazy_init=OK")
    except Exception as _e:
        out.append("lazy_init=ERR:%s:%s" % (type(_e).__name__, str(_e)[:80]))
    try:
        _tb.print_exc(file=_sys.stderr)
    except Exception:
        pass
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
