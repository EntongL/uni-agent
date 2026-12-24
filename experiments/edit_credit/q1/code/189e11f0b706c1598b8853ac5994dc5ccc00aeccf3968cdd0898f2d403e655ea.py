import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _masked_fill_ones_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """OUT = (X > 0) | (X < 1) as a float in {0.0, 1.0}."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    res = ((x > 0) | (x < 1)).to(tl.float32)
    tl.store(OUT_ptr + offs, res, mask=mask)


@triton.jit
def _linear_rows_kernel(X_ptr, W_ptr, B_ptr, OUT_ptr,
                        in_features, out_features,
                        K_BLOCK: tl.constexpr, OUT_BLOCK: tl.constexpr):
    """OUT[i, j] = sum_k X[i, k] * W[j, k] + B[j] for all rows i (grid over rows).

    Tiled over the output columns (j) in blocks of OUT_BLOCK and over K in blocks
    of K_BLOCK so the 2D W tile fits on-device.
    """
    row = tl.program_id(0)
    x_base = X_ptr + row * in_features
    out_base = OUT_ptr + row * out_features

    for o0 in range(0, out_features, OUT_BLOCK):
        offs_o = o0 + tl.arange(0, OUT_BLOCK)
        acc = tl.zeros((OUT_BLOCK,), dtype=tl.float32)
        for k0 in range(0, in_features, K_BLOCK):
            offs_k = k0 + tl.arange(0, K_BLOCK)
            kmask = offs_k < in_features
            x = tl.load(x_base + offs_k, mask=kmask, other=0.0)
            w_ptrs = W_ptr + offs_k[None, :] * out_features + offs_o[:, None]
            w = tl.load(w_ptrs, mask=kmask[None, :], other=0.0)
            acc += tl.sum(w * x[None, :], axis=1)
        b = tl.load(B_ptr + offs_o)
        tl.store(out_base + offs_o, acc + b)


@triton.jit
def _add_bias_kernel(OUT_ptr, B_ptr, n_rows, out_features, BLOCK_SIZE: tl.constexpr):
    """OUT[i, j] += B[j]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (n_rows * out_features)
    j = offs % out_features
    b = tl.load(B_ptr + j, mask=mask)
    val = tl.load(OUT_ptr + offs, mask=mask)
    tl.store(OUT_ptr + offs, val + b, mask=mask)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        device = x.device
        n_rows = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        # Step 1: logical_or(x > 0, x < 1) -> float {0,1}
        X = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_EW = 1024
        grid_ew = triton.cdiv(n_elements, BLOCK_EW)
        _masked_fill_ones_kernel[(grid_ew,)](x, X, n_elements, BLOCK_SIZE=BLOCK_EW)

        # Step 2: linear = X @ W.T + B
        W = self.linear.weight
        B = self.linear.bias
        lin = torch.empty((n_rows, out_features), dtype=torch.float32, device=device)
        K_BLOCK = 64
        OUT_BLOCK = 64
        _linear_rows_kernel[(n_rows,)](X, W, B, lin, in_features, out_features,
                                       K_BLOCK=K_BLOCK, OUT_BLOCK=OUT_BLOCK)

        # Step 3: add self.bias
        n_out = n_rows * out_features
        BLOCK_OUT = 1024
        grid_out = triton.cdiv(n_out, BLOCK_OUT)
        _add_bias_kernel[(grid_out,)](lin, self.bias, n_rows, out_features,
                                      BLOCK_SIZE=BLOCK_OUT)
        return lin
