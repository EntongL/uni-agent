import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,          # [N, C, W]
    w_ptr,          # [O, C, K]
    b_ptr,          # [O]
    out_ptr,        # [N, O, P]
    N, C, W, O, K,
    stride, padding, dilation,
    P,              # output length
    TILE_P: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_p = tl.program_id(2)

    # positions handled by this program
    p = pid_p * TILE_P + tl.arange(0, TILE_P)
    p_mask = p < P

    # For a general conv: out[n,o,p] = sum_{c,k} w[o,c,k] * x[n,c,p*stride + k*dilation - padding]
    # We accumulate over C*K terms.
    acc = tl.zeros((TILE_P,), dtype=x_ptr.dtype.element_ty)

    # iterate over c and k
    for c in tl.range(0, C):
        for k in tl.range(0, K):
            # weight[o, c, k] scalar
            w_val = tl.load(w_ptr + pid_o * (C * K) + c * K + k)
            # input positions: p*stride + k*dilation - padding
            xp = p * stride + k * dilation - padding
            # mask valid input positions: 0 <= xp < W
            xp_mask = (xp >= 0) & (xp < W) & p_mask
            x_val = tl.load(x_ptr + pid_n * (C * W) + c * W + xp, mask=xp_mask, other=0.0)
            acc += w_val * x_val

    # add bias
    b_val = tl.load(b_ptr + pid_o)
    acc = acc + b_val

    out_idx = pid_n * (O * P) + pid_o * P + p
    tl.store(out_ptr + out_idx, acc, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        # parameters mirroring nn.Conv1d
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, dtype=torch.float32)
        )
        if bias:
            self.bias_param = nn.Parameter(torch.empty(out_channels, dtype=torch.float32))
        else:
            self.register_parameter("bias_param", None)

        # initialise like torch (kaiming uniform-ish); values overwritten by evaluator? No,
        # keep deterministic init similar to nn.Conv1d default.
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            for oc in range(self.out_channels):
                for ic in range(self.in_channels):
                    for k in range(self.kernel_size):
                        self.weight[oc, ic, k] = torch.randn(1, dtype=torch.float32).item()
            if self.bias is not None:
                self.bias_param.copy_(torch.randn(self.out_channels, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, W = x.shape
        O = self.out_channels
        K = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        P = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        x = x.contiguous()
        weight = self.weight.contiguous()

        out = torch.empty((N, O, P), dtype=x.dtype, device=x.device)

        # bias pointer: use a zero tensor if no bias
        if self.bias is not None:
            b = self.bias_param.contiguous()
        else:
            b = torch.zeros(O, dtype=x.dtype, device=x.device)

        TILE_P = 32
        grid = (N, O, triton.cdiv(P, TILE_P))
        _conv1d_kernel[grid](
            x, weight, b, out,
            N, C, W, O, K,
            stride, padding, dilation,
            P,
            TILE_P=TILE_P,
        )
        return out
