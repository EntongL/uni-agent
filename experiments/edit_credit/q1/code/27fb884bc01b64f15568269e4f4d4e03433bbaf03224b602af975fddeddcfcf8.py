import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    # compute L2 distance between two 1-D flattened vectors, then sinc(d)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    diff = x - y
    ss = tl.sum(diff * diff, axis=0)
    dist = tl.sqrt(ss)
    PI = 3.14159265358979323846264338327950288419716939937510
    arg = PI * dist
    # sinc(d) = sin(pi*d)/(pi*d); use 1.0 at d==0 (limit)
    val = tl.where(arg == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        N = xf.numel()
        out = torch.empty((), dtype=xf.dtype, device=xf.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        _dist_sinc_kernel[(1,)](xf, yf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    import sys
    ref_path = "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level1_dist_sinc-75dc1e5ec8884d7b9889096428f6d550/reference.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("ref", ref_path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    refm = ref.Model()
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    ref_out = refm(x, y)
    mine = ModelNew()(x, y)
    print("ref:", ref_out)
    print("mine:", mine)
    print("absdiff:", (ref_out - mine).abs().item())
