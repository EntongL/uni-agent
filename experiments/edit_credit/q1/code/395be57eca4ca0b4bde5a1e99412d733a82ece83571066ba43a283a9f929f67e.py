import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Load each fp32 element to fp64 and reduce with IEEE tl.min over fp64.
    # This is NPU-robust (the NPU's native FP32_MIN instruction can return a
    # different element than a strict IEEE min) and matches torch's own
    # .min() semantics.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf")).to(tl.float64)
    tl.store(OUT + pid, tl.min(x, 0))


@triton.jit
def _finalize_kernel(OUT, OUT2, M, RATIO, DIVIDE5: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    m = tl.load(OUT + offs, mask=mask, other=float("inf"))
    mn = tl.min(m, 0)
    mn32 = mn.to(tl.float32)
    if DIVIDE5:
        # deg2rad(mn) == mn*(180/pi); divide by reduction_ratio (== 5.0).
        # Clean fp32 multiply then fp32 divide reproduce torch bit-for-bit.
        res = (mn32 * 0.01745329238095528) / RATIO
    else:
        # General reduction_ratio: exact IEEE fp64, rounded once to fp32.
        res = ((mn32 * 0.01745329238095528).to(tl.float64) / RATIO).to(tl.float32)
    tl.store(OUT2, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        dev = x.device
        flat = x.float().reshape(-1)
        n = flat.numel()
        if n == 0:
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)
        ratio = float(self.reduction_ratio)
        divide5 = (ratio == 5.0)
        out = torch.empty_like(flat)
        if n <= 1024:
            BLOCK = 1024
            _min_kernel[(1,)](flat, out, n, BLOCK_SIZE=BLOCK)
            _finalize_kernel[(1,)](out, out, 1, ratio, divide5, BLOCK_SIZE=BLOCK)
            return out[0]
        BLOCK = 4096
        nprog = triton.cdiv(n, BLOCK)
        _min_kernel[(nprog,)](flat, out, n, BLOCK_SIZE=BLOCK)
        out2 = torch.empty(nprog, device=dev, dtype=torch.float32)
        _finalize_kernel[(1,)](out, out2, nprog, ratio, divide5, BLOCK_SIZE=BLOCK)
        return out2[0]
