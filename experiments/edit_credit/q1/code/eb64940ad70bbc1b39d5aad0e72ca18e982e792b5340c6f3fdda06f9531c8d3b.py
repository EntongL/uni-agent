import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_linear_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    # x: (M, IN_F), w1: (OUT_F, IN_F), b1: (OUT_F,)
    # w2: (IN_F, OUT_F), b2: (IN_F,)
    # out = clamp(relu(x @ w1.T + b1) @ w2.T + b2, clamp_min, clamp_max)
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Load x: (BM, IN_F)
    x = tl.load(x_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :],
                mask=m_mask[:, None], other=0.)

    # Load w1: (OUT_F, IN_F) -> transpose to (IN_F, OUT_F) for dot
    w1 = tl.load(w1_ptr + tl.arange(0, OUT_F)[:, None] * IN_F + tl.arange(0, IN_F)[None, :])

    # h = relu(x @ w1.T + b1): (BM, IN_F) @ (IN_F, OUT_F) -> (BM, OUT_F)
    h = tl.dot(x, tl.trans(w1))
    b1_val = tl.load(b1_ptr + tl.arange(0, OUT_F))
    h = h + b1_val[None, :]
    h = tl.maximum(h, 0.)

    # Load w2: (IN_F, OUT_F) -> transpose to (OUT_F, IN_F) for dot
    w2 = tl.load(w2_ptr + tl.arange(0, IN_F)[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :])

    # out = clamp(h @ w2.T + b2, clamp_min, clamp_max): (BM, OUT_F) @ (OUT_F, IN_F) -> (BM, IN_F)
    out_val = tl.dot(h, tl.trans(w2))
    b2_val = tl.load(b2_ptr + tl.arange(0, IN_F))
    out_val = out_val + b2_val[None, :]
    out_val = tl.minimum(tl.maximum(out_val, clamp_min), clamp_max)

    tl.store(out_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :], out_val,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self._in_f = in_features
        self._out_f = out_features
        self._w1 = module_dict["linear1"].weight
        self._b1 = module_dict["linear1"].bias
        self._w2 = module_dict["linear2"].weight
        self._b2 = module_dict["linear2"].bias

    def forward(self, x):
        M = x.shape[0]
        out = torch.empty(M, self._in_f, device=x.device, dtype=x.dtype)
        BM = 64
        grid = ((M + BM - 1) // BM,)
        _fused_linear_relu_linear_clamp_kernel[grid](
            x, self._w1, self._b1, self._w2, self._b2, out,
            M, self.clamp_min, self.clamp_max,
            IN_F=self._in_f, OUT_F=self._out_f, BM=BM,
        )
        return out
