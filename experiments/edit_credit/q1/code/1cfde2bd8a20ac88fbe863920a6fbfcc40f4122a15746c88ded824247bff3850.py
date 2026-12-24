import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused: y = isnan( log_softmax( Linear(x), dim=1 ) )
#   Linear : pre[b, o] = sum_i x[b, i] * W[o, i] + bias[o]      W:[OUT,IN], bias:[OUT]
#   logsm  : lsm[b, o] = pre[b, o] - logsum_o( exp(pre[b, :]) )  over o (dim=1)
#   isnan  : out[b, o] = isnan(lsm[b, o])                       -> bool [B, OUT]
#
# One program per batch row. IN and OUT are power-of-two for this op (128 / 64),
# so each fits a single vector/tile and no masking is required.


@triton.jit
def _fused_kernel(
    x_ptr,        # [B, IN]  fp32
    w_ptr,        # [OUT, IN] fp32
    b_ptr,        # [OUT]    fp32
    out_ptr,      # [B, OUT] bool
    IN: tl.constexpr,
    OUT: tl.constexpr,
):
    row = tl.program_id(0)

    i_in = tl.arange(0, IN)
    i_out = tl.arange(0, OUT)

    xr = tl.load(x_ptr + row * IN + i_in)                          # [IN]
    wt = tl.load(w_ptr + i_out[:, None] * IN + i_in[None, :])      # [OUT, IN]
    bt = tl.load(b_ptr + i_out)                                    # [OUT]

    # GEMM row: reduce over IN -> [OUT]
    pre = tl.sum(xr[None, :] * wt, axis=1) + bt                    # [OUT]

    # numerically-stable log-softmax over the OUT axis (dim=1)
    mx = tl.max(pre, 0)
    e = tl.exp(pre - mx)
    lse = mx + tl.log(tl.sum(e, 0))                                # scalar
    lsm = pre - lse                                                # [OUT]

    # NaN test via IEEE self-inequality (this Triton build lacks tl.math.isnan):
    # a value is NaN iff it is not equal to itself.
    isn = lsm != lsm
    tl.store(out_ptr + row * OUT + i_out, isn)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Real nn.Linear so weight/bias are genuine fp32 params that .npu()/to()
        # relocate and that we hand (as tensors) to the Triton pointer params.
        self.linear = nn.Linear(int(in_features), int(out_features))
        self.IN = int(in_features)
        self.OUT = int(out_features)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dev = x.device
        out = torch.empty((B, self.OUT), dtype=torch.bool, device=dev)

        grid = (B,)
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            IN=self.IN, OUT=self.OUT,
        )
        return out
