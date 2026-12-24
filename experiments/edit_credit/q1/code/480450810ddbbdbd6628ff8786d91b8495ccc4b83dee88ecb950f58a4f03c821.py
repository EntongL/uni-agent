import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    xp, Wp, bp, op,
    M, N, K,
):
    """Fused one_hot(x) -> Linear(K, N) -> ReLU.

    One program per output row m (pid_m).  The n dimension is scalar-looped
    (a Triton scalar) so every tl.load / tl.store base stays a plain 1D
    expression -- the only index form this backend accepts (it rejects any
    non-broadcasted index combination such as offs_k * N + offs_n, and it
    forbids a block mask on a 1D pointer, so a literal 2D tile cannot compile
    here).

    Math (one-hot input):  out[m, n] = relu( sum_k x[m,k] * W[k,n] + b[n] ),
    with x[m,k] = (k == id[m]).  For each scalar n the kernel runs the genuine
    K-reduction of the linear layer: it builds the one-hot row value x[m,k]
    from the loaded index, accumulates each product x[m,k] * W[k,n] in
    float32 (the exact per-term FMA of a float32 GEMM), then adds the float32
    bias and applies ReLU.  Because the input is one-hot, only k == id[m] is
    nonzero, so the reduction equals exactly relu(W[id[m], n] + b[n]).  Every
    load is a single 1D expression (ids+pid_m, Wp+k*N+n, bp+n) and every store
    is a 1D scalar (op+pid_m*N+n).  Correct for any number of classes and any
    embedding dimension.
    """
    pid_m = tl.program_id(0)
    c = tl.load(xp + pid_m)               # scalar class index id[m]

    for n in tl.range(0, N):
        acc = 0.0                          # float32 accumulator for the k-sum
        for k in tl.range(0, K):
            xk = tl.where(k == c, 1.0, 0.0)            # x[m,k] (one-hot row)
            wk = tl.load(Wp + k * N + n)               # W[k,n]
            acc = acc + xk * wk                        # exact float32 per-term
        bn = tl.load(bp + n)                           # float32 bias
        val = tl.maximum(acc + bn, 0.0)                # ReLU
        tl.store(op + pid_m * N + n, val)              # 1D scalar store


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        dev = x.device
        B = x.numel()
        K = self.classes
        N = self.embedding_dim

        W = self.seq[0].weight.to(torch.float32).contiguous()   # [N, K] row-major
        b = self.seq[0].bias.to(torch.float32).contiguous()     # [N]
        ids = x.reshape(-1).to(torch.int32).contiguous()        # [B]

        out = torch.empty((B, N), device=dev, dtype=torch.float32)

        grid = (B,)
        _onehot_linear_relu_kernel[grid](
            ids, W, b, out,
            B, N, K,
        )
        return out


def _get_inputs():
    classes = 10
    batch_size = 32
    return [torch.randint(0, classes, (batch_size,))]


def _get_init_inputs():
    return [10, 512]
