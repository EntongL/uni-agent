import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(
    X, OUT,
    N: tl.constexpr, BLOCK: tl.constexpr, NTILES: tl.constexpr,
):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for i in tl.static_range(NTILES):
        x = tl.load(base + i * BLOCK + offs)
        x = tl.where(tl.math.isnan(x), 0.0, x)
        acc += x
    tl.store(OUT + row, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        new_shape = self.new_shape
        if len(new_shape) == 1:
            flat = x.reshape(-1)
            return flat

        # resolve unknown dim(s) in new_shape
        n_elems = x.numel()
        resolved = list(new_shape)
        known = 1
        for s in resolved:
            if s is not None and s != -1:
                known *= int(s)
        if known <= 0:
            known = 1
        for i, s in enumerate(resolved):
            if s is None or s == -1:
                resolved[i] = max(1, n_elems // known)
        view_shape = tuple(resolved)

        try:
            reshaped = x.reshape(view_shape)
        except RuntimeError:
            reshaped = x.reshape(-1).reshape(view_shape)
        reshaped = reshaped.contiguous()

        R = reshaped.shape[0]
        N = reshaped.numel() // R if R > 0 else 0
        out = torch.empty((R,), dtype=reshaped.dtype, device=reshaped.device)

        BLOCK = 128
        if N % BLOCK != 0:
            # pick power-of-two block >= N for the small-row case
            b = 16
            while b < N:
                b *= 2
            BLOCK = b
        NTILES = N // BLOCK
        _nansum_row_kernel[(R,)](reshaped, out, N=N, BLOCK=BLOCK, NTILES=NTILES)
        return out
