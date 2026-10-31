import torch
import torch.nn as nn
import torch.nn.functional as F


class DCENet(nn.Module):
    """DCE-Net from Zero-DCE (Guo et al., CVPR 2020).

    Defaults (7 layers, 32 channels, 8 iterations) reproduce the paper and use the
    official repo's layer names, so its released state_dict loads directly.
    `depth` must be odd: (depth+1)/2 plain layers, then mirrored concat layers.
    """

    def __init__(self, channels: int = 32, depth: int = 7, n_iter: int = 8):
        super().__init__()
        if depth < 3 or depth % 2 == 0:
            raise ValueError("depth must be an odd number >= 3")
        self.channels, self.depth, self.n_iter = channels, depth, n_iter
        self.n_plain = (depth + 1) // 2

        layers = []
        for i in range(depth):
            if i == 0:
                in_ch = 3
            elif i < self.n_plain:
                in_ch = channels
            else:
                in_ch = 2 * channels
            out_ch = 3 * n_iter if i == depth - 1 else channels
            layers.append(nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=True))
        for i, layer in enumerate(layers, start=1):
            setattr(self, f"e_conv{i}", layer)
        self._layers = layers

        for layer in layers:
            nn.init.normal_(layer.weight, 0.0, 0.02)

    def config(self) -> dict:
        return {"channels": self.channels, "depth": self.depth, "n_iter": self.n_iter}

    def forward(self, x: torch.Tensor):
        """Returns (enhanced image, curve maps A with 3*n_iter channels)."""
        feats = []
        h = x
        for layer in self._layers[: self.n_plain]:
            h = F.relu(layer(h))
            feats.append(h)
        # Each decoder layer concatenates the previous output with its mirrored encoder feature.
        for j, layer in enumerate(self._layers[self.n_plain : -1]):
            skip = feats[self.n_plain - 2 - j]
            h = F.relu(layer(torch.cat([skip, h], dim=1)))
        A = torch.tanh(self._layers[-1](torch.cat([feats[0], h], dim=1)))

        out = x
        for r in torch.split(A, 3, dim=1):
            # LE(x) = x + alpha*x*(1-x), written as in the official code (alpha = -r).
            out = out + r * (out.pow(2) - out)
        return out, A


def load_model(path: str, map_location="cpu") -> DCENet:
    """Loads our checkpoints ({'config', 'state_dict'}) or the official raw state_dict."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model = DCENet(**ckpt["config"])
        state = ckpt["state_dict"]
    else:
        model = DCENet()
        state = ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.eval()
