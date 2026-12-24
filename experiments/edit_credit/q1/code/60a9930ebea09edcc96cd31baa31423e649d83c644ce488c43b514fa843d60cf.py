import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr,          # (B, S, D) contiguous
    y_ptr,          # (S, D, B) contiguous
    B, S, D,
    p,
    EPS: tl.constexpr,
    IS_P1: tl.constexpr,
    IS_P2: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # Mirror the reference op order in fp32 so it tracks F.normalize's own
    # fp32 reduction:
    #   t = torch.transpose(x, 0, 1).contiguous()  # (S, D, B)
    #   F.normalize(t, p=p, dim=0)                 # divide each (d, b) column
    #                                              # (length S) by its Lp norm
    # torch.transpose(...).contiguous() produces the (S, D, B) tensor whose
    # contiguous dim-0 reduction sums the sequence axis s in ascending order,
    # the same element order as the reference's aten reduce(dim=0) on the
    # transposed layout.  Each program owns one (d, b) column (a contiguous
    # s-slice of x[b, :, d]) and accumulates s in ascending order, in fp32.
    pid = tl.program_id(0)
    d = pid // B
    b = pid % B

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # x[b, s, d]  stride: b -> S*D, s -> D, d -> 1
    col = tl.load(x_ptr + b * (S * D) + offs_s * D + d, mask=mask_s, other=0.0)
    abs_col = tl.abs(col)

    if IS_P1:
        # L1 norm: sum(|x|) over s.
        norm = tl.sum(abs_col, axis=0)
    elif IS_P2:
        # L2 norm: sqrt(sum(x^2)) over s.
        norm = tl.sqrt(tl.sum(col * col, axis=0))
    else:
        # General Lp norm: (sum(|x|^p))^(1/p) over s.
        term = tl.exp(p * tl.log(abs_col + EPS))
        norm = tl.exp((tl.sum(term, axis=0)) / p)

    # F.normalize replaces a zero norm with 1.0 so the result stays finite.
    norm = tl.where(norm < EPS, 1.0, norm)
    out = col / norm

    # y[s, d, b]  stride: s -> D*B, d -> B, b -> 1
    tl.store(y_ptr + offs_s * (D * B) + d * B + b, out, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        y = torch.empty((S, D, B), dtype=x.dtype, device=x.device)
        BLOCK_S = triton.next_power_of_2(S)
        p = float(self.p)
        is_p1 = abs(p - 1.0) < 1e-6
        is_p2 = abs(p - 2.0) < 1e-6
        _transpose_normalize_kernel[(D * B,)](
            x, y, B, S, D, p,
            EPS=1e-12,
            IS_P1=is_p1,
            IS_P2=is_p2,
            BLOCK_S=BLOCK_S,
        )
        return y
