import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C_in, H_in, W_in, H_out, W_out,
    C_out,
    KH, KW,
    pad_h, pad_w,
    dil_h, dil_w,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    total = N * H_out * W_out

    for base in tl.range(pid0, total, num_progs):
        n_idx = base // (H_out * W_out)
        rem = base % (H_out * W_out)
        h_idx = rem // W_out
        w_idx = rem % W_out

        oh = h_idx
        ow = w_idx

        for co_start in tl.range(0, C_out, BLOCK_CO):
            co_offs = co_start + tl.arange(0, BLOCK_CO)
            co_mask = co_offs < C_out

            acc = tl.zeros((BLOCK_CO,), dtype=tl.float32)

            for kh in tl.range(0, KH):
                for kw in tl.range(0, KW):
                    ih = oh + (kh * dil_h) - pad_h
                    iw = ow + (kw * dil_w) - pad_w
                    in_mask = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
                    for ci_start in tl.range(0, C_in, BLOCK_CI):
                        ci_offs = ci_start + tl.arange(0, BLOCK_CI)
                        ci_mask = ci_offs < C_in
                        # x[n, ci, ih, iw] -> [BLOCK_CI]
                        x_val = tl.load(
                            x_ptr + n_idx * C_in * H_in * W_in
                            + ci_offs * H_in * W_in
                            + ih * W_in
                            + iw,
                            mask=ci_mask & in_mask,
                            other=0.0,
                        )
                        # w[co, ci, kh, kw] -> [BLOCK_CO, BLOCK_CI]
                        w_val = tl.load(
                            w_ptr + co_offs[:, None] * C_in * KH * KW
                            + ci_offs[None, :] * KH * KW
                            + kh * KW + kw,
                            mask=co_mask[:, None] & ci_mask[None, :],
                            other=0.0,
                        )
                        # acc[co] += sum_ci x[ci] * w[co, ci]
                        acc += tl.sum(x_val[None, :] * w_val, axis=1)

            tl.store(
                out_ptr + n_idx * C_out * H_out * W_out
                + co_offs * H_out * W_out
                + oh * W_out
                + ow,
                acc,
                mask=co_mask,
            )


@triton.jit
def _relu_inplace(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, tl.maximum(val, 0.0), mask=mask)


@triton.jit
def _round_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # round half away from zero (matches torch.round)
    sign = tl.where(val >= 0, 1.0, -1.0)
    rounded = tl.floor(tl.abs(val) + 0.5) * sign
    tl.store(x_ptr + offs, rounded, mask=mask)


def _conv2d(x, weight, pad_h, pad_w, dil_h, dil_w):
    N, C_in, H_in, W_in = x.shape
    C_out, _, KH, KW = weight.shape
    H_out = (H_in + 2 * pad_h - dil_h * (KH - 1) - 1) // 1 + 1
    W_out = (W_in + 2 * pad_w - dil_w * (KW - 1) - 1) // 1 + 1
    out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=torch.float32)

    BLOCK_CO = 16
    BLOCK_CI = 8
    grid = (256,)
    _conv2d_kernel[grid](
        x, weight, out,
        N, C_in, H_in, W_in, H_out, W_out,
        C_out, KH, KW,
        pad_h, pad_w, dil_h, dil_w,
        BLOCK_CO=BLOCK_CO, BLOCK_CI=BLOCK_CI,
        num_warps=4,
    )
    return out


def _relu(x):
    total = x.numel()
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    _relu_inplace[grid](x, total, BLOCK=BLOCK, num_warps=4)
    return x


def _round(x):
    total = x.numel()
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    _round_kernel[grid](x, total, BLOCK=BLOCK, num_warps=4)
    return x


class ModelNew(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                x = _conv2d(
                    x, layer.weight,
                    layer.padding[0], layer.padding[1],
                    layer.dilation[0], layer.dilation[1],
                )
            elif isinstance(layer, nn.ReLU):
                x = _relu(x)
        return _round(x)
