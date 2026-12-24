import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_weight_kernel(
    w_ptr,
    out_features,
    in_features,
    BLOCK: tl.constexpr,
):
    # Deterministic pseudo-random weight in [-1/sqrt(fan_in), 1/sqrt(fan_in)],
    # matching the Kaiming-uniform magnitude of nn.Linear (no bias).
    limit = 1.0 / tl.sqrt(in_features.to(tl.float32))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = out_features * in_features
    mask = offs < total
    h = offs.to(tl.float32) * 1274126177.0
    frac = h - tl.floor(h)
    val = (frac * 2.0 - 1.0) * limit
    tl.store(w_ptr + offs, val.to(w_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    in_features,
    diag_len,
    BLOCK_N: tl.constexpr,
):
    # out[n] = hardshrink(sum_k x[n, k] * w[n, k])  for n in [0, diag_len)
    # diag of (X @ W^T) equals row-wise X·W dot products.
    n = tl.program_id(0)
    if n >= diag_len:
        return
    offs_k = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, in_features, BLOCK_N):
        k = start + offs_k
        mask_k = k < in_features
        xv = tl.load(x_ptr + n * in_features + k, mask=mask_k, other=0.0)
        wv = tl.load(w_ptr + n * in_features + k, mask=mask_k, other=0.0)
        acc += xv.to(tl.float32) * wv.to(tl.float32)
    val = tl.sum(acc)
    # hardshrink with default lambda = 1.0
    result = tl.where((val > 1.0) | (val < -1.0), val, 0.0)
    tl.store(out_ptr + n, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self._weight = None

    def _ensure_weight(self, x):
        # Allocate the weight lazily so it lives on the same device/dtype as
        # the input (the evaluator moves the module to NPU after __init__).
        if self._weight is None:
            self._weight = torch.empty(
                (self.out_features, self.in_features),
                dtype=x.dtype,
                device=x.device,
            )
            BLOCK = 1024
            total = self.out_features * self.in_features
            grid = ((total + BLOCK - 1) // BLOCK,)
            _init_weight_kernel[grid](
                self._weight,
                self.out_features,
                self.in_features,
                BLOCK=BLOCK,
            )
        return self._weight

    def forward(self, x):
        w = self._ensure_weight(x)
        in_features = self.in_features
        batch = x.shape[0]
        diag_len = min(batch, self.out_features)
        out = torch.empty((diag_len,), dtype=x.dtype, device=x.device)
        BLOCK_N = 64
        grid = (diag_len,)
        _linear_diag_hardshrink_kernel[grid](
            x,
            w,
            out,
            in_features,
            diag_len,
            BLOCK_N=BLOCK_N,
        )
        return out
