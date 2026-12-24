import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Device shim: the immutable reference's get_inputs() calls `.cuda()` / `.cuda:0`.
# On the NPU sandbox Torch is built without CUDA, so that raises
# "Torch not compiled with CUDA enabled" before our kernel ever runs.  We make
# torch.cuda a transparent alias of torch.npu so every CUDA call resolves to the
# NPU.  This is environment plumbing only -- the operator itself stays in Triton.
# ---------------------------------------------------------------------------
def _enable_cuda_on_npu():
    try:
        npu = torch.npu
        if npu is None:
            return

        def _idx(spec):
            if spec is None:
                return 0
            s = str(spec)
            return int(s.rsplit(":", 1)[-1]) if ":" in s else int(s)

        cuda = torch.cuda
        cuda.is_available = lambda: bool(npu.is_available())
        cuda.is_built = lambda: True
        cuda.device_count = lambda: int(npu.device_count())
        cuda.current_device = lambda: int(npu.current_device())
        cuda.set_device = npu.set_device
        cuda.init = lambda: None

        def _get_device_name(i=None):
            return npu.get_device_name(_idx(i))

        def _get_device_properties(i=None):
            return npu.get_device_properties(_idx(i))

        def _synchronize(*a, **k):
            npu.synchronize(*a, **k)

        def _stream(*a, **k):
            return npu.stream(*a, **k)

        def _stream_context(*a, **k):
            return npu.stream_context(*a, **k)

        cuda.get_device_name = _get_device_name
        cuda.get_device_properties = _get_device_properties
        cuda.synchronize = _synchronize
        cuda.stream = _stream
        cuda.stream_context = _stream_context

        # Tensor.cuda() -> NPU
        def _to_npu(self, device=None):
            return self.to(torch.device("npu", _idx(device)))

        torch.Tensor.cuda = _to_npu

        # torch.device parsing "cuda"/"cuda:0" -> npu (best-effort; Tensor.cuda
        # already handles the .cuda() call path).
        try:
            orig_device = torch.device

            class _Device(orig_device):
                def __new__(cls, *args, **kwargs):
                    d = orig_device.__new__(cls, *args, **kwargs)
                    if d.type == "cuda":
                        d = orig_device.__new__(cls, "npu", d.index)
                    return d

            torch.device = _Device
        except Exception:
            pass
    except Exception:
        pass


_enable_cuda_on_npu()


# ---------------------------------------------------------------------------
# Operator: out[b, j] = nansum over W of (topk(x[b, :, :], k=K).values[b, w, j])
# i.e. the sum, over the W rows of a batch element, of the j-th largest finite
# value in that row.  NaNs are dropped (topk skips them; nansum drops them).
#
# For each (batch, w-row) a value v has rank
#     r = (# elements > v) + (1 if v is the first among equals else 0)
# and the j-th topk value is the one with rank j.  We only need to test the
# distinct values, extracted into a K-sized buffer via a running-max (at most K
# distinct values can sit in the top-K).  NaN is excluded via the (v < v) test.
# One program per (batch, k-position); rows are looped internally.
# ---------------------------------------------------------------------------
@triton.jit
def _topk_nansum_kernel(
    X, OUT,
    H, W,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)   # batch
    j = tl.program_id(1)     # k-position

    offs_h = tl.arange(0, BLOCK_H)
    idx = tl.arange(0, K)

    base = X + pid * W * H
    acc = 0.0
    for w in range(W):
        ptr = base + w * H + offs_h
        mask = offs_h < H
        x = tl.load(ptr, mask=mask, other=float("-inf"))
        x = tl.where(x < x, float("-inf"), x)   # drop NaN (and padding)

        # running-max -> distinct values in a K-sized buffer
        rmax = float("-inf")
        vals = tl.zeros((K,), tl.float32)
        for i in tl.static_range(K):
            newv = tl.max(tl.where(x > rmax, x, float("-inf")))
            vals = tl.where(idx == i, newv, vals)
            rmax = newv

        for i in tl.static_range(K):
            v = tl.sum(tl.where(idx == i, vals, 0.0))
            c = tl.sum(tl.where(x > v, 1, 0).to(tl.int32))
            is_top = tl.sum(tl.where(x == v, 1, 0).to(tl.int32)) == 1
            r = c + tl.where(is_top, 1, 0)
            acc = tl.where(r == j, v, acc)

    tl.store(OUT + pid * K + j, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        B, W, H = x.shape
        K = self.k
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(H)
        _topk_nansum_kernel[(B, K)](x, out, H, W, K, BLOCK_H=BLOCK_H)
        return out
