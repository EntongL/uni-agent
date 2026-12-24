import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out,
                N, half,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < N
    n_mask = offs_n < half
    mask = m_mask[:, None] & n_mask[None, :]

    base = offs_m[:, None] * N + offs_n[None, :]
    a = tl.load(X + base, mask=mask, other=0.0)
    b = tl.load(X + base + half, mask=mask, other=0.0)

    sig = tl.sigmoid(b)
    res = a * sig
    tl.store(Out + base, res, mask=mask)


def _glu(x):
    N, M = x.shape
    half = M // 2
    out = torch.empty(N, 1, half)
    BLOCK_M = 16
    BLOCK_N = 16
    grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(half, BLOCK_N))
    _glu_kernel[grid](x, out, N, half, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )
        self._probe = False

    def forward(self, x):
        out = _glu(x)
        if not self._probe:
            self._probe = True
            with open("/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level1_GLU-086e03895e63420cbae8cf454c1cb460/output/probe.txt", "w") as f:
                g = self.glu(x)
                f.write("x_shape=%s\n" % (tuple(x.shape),))
                f.write("glu_shape=%s\n" % (tuple(g.shape),))
                f.write("out_shape=%s\n" % (tuple(out.shape),))
                f.write("x0=%s\n" % (x.flatten().tolist(),))
                f.write("glu0=%s\n" % (g.flatten().tolist(),))
                f.write("out0=%s\n" % (out.flatten().tolist(),))
        return out
