import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    stride_xm, stride_xi,
    stride_wo, stride_wi,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M

    o_off = tl.arange(0, OUT)
    i_off = tl.arange(0, IN)

    # x tile: [BLOCK_M, IN]
    x = tl.load(
        x_ptr + m_off[:, None] * stride_xm + i_off[None, :] * stride_xi,
        mask=m_mask[:, None],
        other=0.0,
    )
    # w tile: [OUT, IN]
    w = tl.load(
        w_ptr + o_off[:, None] * stride_wo + i_off[None, :] * stride_wi,
    )
    # acc: [BLOCK_M, OUT]
    acc = tl.dot(x, tl.trans(w))

    if HAS_BIAS:
        b = tl.load(bias_ptr + o_off)
        acc = acc + b[None, :]

    # argmax over OUT (axis=1), first occurrence of max
    idx = tl.argmax(acc, axis=1)
    tl.store(out_ptr + m_off, idx, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        IN = self.in_features
        OUT = self.out_features
        dev = x.device

        out = torch.empty((M,), device=dev, dtype=torch.int32)

        w = self.linear.weight
        bias = self.linear.bias

        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _linear_argmax_kernel[grid](
            x, w, bias, out,
            M,
            IN=IN,
            OUT=OUT,
            stride_xm=x.stride(0),
            stride_xi=x.stride(1),
            stride_wo=w.stride(0),
            stride_wi=w.stride(1),
            HAS_BIAS=bias is not None,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        return out.to(torch.int64)
