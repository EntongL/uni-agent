import torch
import triton
import triton.language as tl


@triton.jit
def _polar_tile_kernel(X, OUTF, K, OUT_N, REDUCE_DIM, BLOCK_K: tl.constexpr):
    # single-tile reduction: BLOCK_K >= K, masked. OUTF float32 (OUT_N,2): [re,im]; view cfloat.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    kmask = offs < K
    if REDUCE_DIM == 1:
        ptrs = X + pid * K + offs
    else:
        ptrs = X + offs * OUT_N + pid
    vals = tl.load(ptrs, mask=kmask, other=0.0)
    cnt = tl.sum((vals != 0).to(tl.int32))
    anyflag = cnt > 0
    r = tl.where(anyflag, 1.0, 0.0)
    theta = r
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    tl.store(OUTF + pid * 2 + 0, real)
    tl.store(OUTF + pid * 2 + 1, imag)


@triton.jit
def _polar_loop_kernel(X, OUTF, K, OUT_N, REDUCE_DIM, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    cnt = 0
    for start in tl.range(0, K, BLOCK_K):
        kk = start + offs
        kmask = kk < K
        if REDUCE_DIM == 1:
            ptrs = X + pid * K + kk
        else:
            ptrs = X + kk * OUT_N + pid
        vals = tl.load(ptrs, mask=kmask, other=0.0)
        cnt += tl.sum((vals != 0).to(tl.int32))
    anyflag = cnt > 0
    r = tl.where(anyflag, 1.0, 0.0)
    theta = r
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    tl.store(OUTF + pid * 2 + 0, real)
    tl.store(OUTF + pid * 2 + 1, imag)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        rd = self.input_size
        if rd == 1:
            OUTN = shp[0]
            K = shp[1]
        else:
            OUTN = shp[1]
            K = shp[0]
        buf = torch.empty(OUTN, 2, dtype=torch.float32, device=x.device)
        grid = (OUTN,)

        if K <= 32768:
            BLOCK_K = triton.next_power_of_2(K)
            _polar_tile_kernel[grid](x, buf, K, OUTN, rd, BLOCK_K=BLOCK_K)
        else:
            BLOCK_K = 4096
            _polar_loop_kernel[grid](x, buf, K, OUTN, rd, BLOCK_K=BLOCK_K)
        out = buf.view(torch.cfloat).reshape(OUTN)
        return out
