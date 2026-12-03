import torch


class Model(torch.nn.Module):
    def forward(self, a, b, scale):
        return ((a.float() @ b.float()) * scale.float()[:, None]).half()


def get_inputs():
    return [torch.randn(128, 512, dtype=torch.float16),
            torch.randn(512, 768, dtype=torch.float16),
            torch.randn(128, dtype=torch.float16)]


def get_init_inputs():
    return []
