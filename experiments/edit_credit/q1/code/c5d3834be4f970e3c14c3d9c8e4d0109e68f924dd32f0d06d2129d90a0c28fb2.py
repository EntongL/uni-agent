import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_stage(
    in_ptr, out_ptr, w_ptr, b_ptr,
    k_off, o_off, k, n,
    eps,
    nrow, tmp_stride,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    colm = cols < n
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for ks in range(0, k, BLOCK_K):
        kcols = ks + tl.arange(0, BLOCK_K)
        km = kcols < k
        xv = tl.load(in_ptr + row * k + kcols, mask=km, other=0.0)
        xv = xv.to(tl.float32)
        wmat = tl.load(
            w_ptr + (o_off + cols)[None, :] * k + (k_off + kcols)[:, None],
            mask=colm[None, :] & km[:, None], other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wmat * xv[:, None], axis=0)
    bias = tl.load(b_ptr + (o_off + cols), mask=colm, other=0.0).to(tl.float32)
    y = acc + bias
    y = tl.where(colm, y, 0.0)
    mean = tl.sum(y) / n
    centered = y - mean
    var = tl.sum(centered * centered) / n
    rstd = 1.0 / tl.sqrt(var + eps)
    res = (centered * rstd).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * tmp_stride + (o_off + cols), res, mask=colm)


@triton.jit
def _fused_layers_kernel(
    x_ptr, tmp_ptr, out_ptr,
    k0, n0, k1, n1, k2, n2,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    eps,
    nrow,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= nrow:
        return
    tmp_stride = nrow
    _ln_stage(x_ptr, tmp_ptr, w0_ptr, b0_ptr, 0, 0, k0, n0, eps, nrow, tmp_stride, BLOCK_K, BLOCK_N)
    _ln_stage(tmp_ptr, tmp_ptr, w1_ptr, b1_ptr, 0, n0, k1, n1, eps, nrow, tmp_stride, BLOCK_K, BLOCK_N)
    _ln_stage(tmp_ptr, out_ptr, w2_ptr, b2_ptr, n0, 0, k2, n2, eps, nrow, n2, BLOCK_K, BLOCK_N)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        dev = x.device
        rows = x.shape[0]
        dt = torch.float32
        x32 = x.to(dt)
        tmp = torch.empty((self.input_dim + self.hidden_dim, rows), device=dev, dtype=dt)
        out = torch.empty((rows, self.hidden_dim), device=dev, dtype=x.dtype)
        l0, l1, l2 = list(self.layers.values())
        w0, b0 = l0.weight, l0.bias
        w1, b1 = l1.weight, l1.bias
        w2, b2 = l2.weight, l2.bias
        grid = (rows,)
        _fused_layers_kernel[grid](
            x32, tmp, out,
            self.input_dim, self.hidden_dim, self.hidden_dim, self.hidden_dim,
            self.hidden_dim, self.hidden_dim,
            w0, b0, w1, b1, w2, b2,
            1e-5, rows,
            BLOCK_K=triton.next_power_of_2(self.input_dim),
            BLOCK_N=triton.next_power_of_2(self.hidden_dim),
            num_warps=4,
        )
        return out
