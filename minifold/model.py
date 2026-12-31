"""A small sequence-to-distance model and a port of the original baseline."""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from .data import ALPHABET, Chain

# Fine resolution around a Cα contact, with wider bins in the long-distance tail.
CENTERS = torch.tensor(
    [
        3.8,
        4.8,
        5.5,
        6.2,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        14.0,
        16.0,
        18.0,
        20.0,
        22.0,
        24.0,
        27.0,
        30.0,
        34.0,
        39.0,
        46.0,
        55.0,
    ]
)
EDGES = (CENTERS[1:] + CENTERS[:-1]) / 2


def encode(sequence: str) -> torch.Tensor:
    return torch.tensor([ALPHABET.index(a) for a in sequence])


def volume(x: torch.Tensor) -> torch.Tensor:
    """Signed volume of successive bond triples, invariant to proper rotations."""
    b = x.diff(dim=0) / 3.8
    return (torch.linalg.cross(b[:-2], b[1:-1]) * b[2:]).sum(-1)


class MiniFold(nn.Module):
    # Residue width, convolution width, pair width and number of attention blocks.
    SIZES: ClassVar = {"tiny": (48, 64, 24, 1), "medium": (192, 256, 64, 4)}

    def __init__(self, size="tiny"):
        super().__init__()
        self.size_name = size
        width, hidden, pairs, depth = self.SIZES[size]
        self.register_buffer("edges", EDGES, persistent=False)
        self.embedding = nn.Embedding(len(ALPHABET), width)
        self.local = nn.Sequential(
            nn.Conv1d(width, hidden, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, width, 5, padding=2),
        )
        blocks = [
            nn.TransformerEncoderLayer(width, 4, 2 * width, batch_first=True, activation="gelu")
            for _ in range(depth)
        ]
        # Preserve parameter names for existing 55k checkpoints.
        self.encoder = blocks[0] if depth == 1 else nn.Sequential(*blocks)
        self.chirality = nn.Linear(width, 1)
        self.project = nn.Linear(width, pairs)
        self.separation = nn.Embedding(33, pairs)
        self.size = nn.Linear(1, pairs)
        self.transition = nn.Sequential(
            nn.LayerNorm(pairs),
            nn.Linear(pairs, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, pairs),
        )
        self.triangle = nn.Linear(pairs, 4)
        self.update = nn.Linear(4, pairs)
        self.recycle = nn.Linear(len(CENTERS), pairs, bias=False)
        self.out = nn.Linear(pairs, len(CENTERS))

    @classmethod
    def from_checkpoint(cls, checkpoint):
        model = cls(checkpoint.get("size", "tiny"))
        model.load_state_dict(checkpoint.get("weights", checkpoint))
        return model.eval()

    def forward(self, tokens: torch.Tensor, cycles: int = 2):
        """One unpadded chain. Recycle pair distributions with shared weights."""
        x = self.embedding(tokens)
        x = self.encoder(x + self.local(x.T).T)
        chirality = self.chirality(x[1:-2]).squeeze(-1).tanh()
        residue = self.project(x)
        n = len(tokens)
        index = torch.arange(n, device=tokens.device)
        sep = (index[:, None] - index).abs()
        z = residue[:, None] + residue[None, :]
        z = z + self.separation(sep.clamp(max=32)) + self.size(x.new_tensor([n / 150]))
        base = z
        for _ in range(cycles):
            # Aggregate i-k and j-k paths through all possible third residues k.
            edges = self.triangle(z).tanh().permute(2, 0, 1)
            shared = (edges @ edges.mT / n).permute(1, 2, 0)
            z = z + self.update(shared)
            logits = self.out(z + self.transition(z))
            z = base + self.recycle(logits.softmax(-1))
        return logits, chirality


def loss(model: MiniFold, chain: Chain) -> torch.Tensor:
    device = model.edges.device
    logits, signed = model(encode(chain.sequence).to(device))
    coords = torch.as_tensor(chain.coords, dtype=torch.float32, device=device)
    valid = torch.as_tensor(chain.observed, device=device)
    pairs = (valid[:, None] & valid[None, :]).triu(diagonal=1)
    distances = torch.cdist(coords.nan_to_num(), coords.nan_to_num())[pairs]
    ce = F.cross_entropy(logits[pairs], torch.bucketize(distances, model.edges), reduction="none")
    # Upweight local geometry, which otherwise contributes very few of the L² labels.
    i, j = pairs.nonzero(as_tuple=True)
    weight = 1 + 5 * (j - i <= 6)
    objective = (ce * weight).sum() / weight.sum()
    windows = valid.unfold(0, 4, 1).all(-1)
    if windows.any():
        objective = objective + F.mse_loss(signed[windows], volume(coords)[windows])
    return objective


class Original(nn.Module):
    """Port of the original one-hot Dense / 8 x 32 attention / Dense model."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(20, 128), nn.GELU(), nn.LayerNorm(128))
        self.qkv = nn.Linear(128, 3 * 8 * 32)
        self.output = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, tokens, *, key_mask=None):
        x = self.input(F.one_hot(tokens, 21)[..., :20].float())
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 8, 32).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        return self.output(y.transpose(1, 2).reshape(b, n, 256))


def train_original(chains: list[Chain], epochs: int, seed: int, *, mask_padding=False) -> Original:
    """Reproduce the old padded MSE or exclude padding from attention and loss."""
    torch.manual_seed(seed)
    net = Original()
    optimizer = torch.optim.Adam(net.parameters())
    pad = nn.utils.rnn.pad_sequence
    tokens = pad([encode(c.sequence) for c in chains], batch_first=True, padding_value=20)
    targets = pad([torch.tensor(c.coords, dtype=torch.float32) for c in chains], batch_first=True)
    valid = targets.isfinite().all(-1)
    positions = (
        torch.arange(tokens.shape[1]) < torch.tensor([len(c.sequence) for c in chains])[:, None]
    )
    if mask_padding:
        valid &= positions
    for _ in range(epochs):
        for idx in torch.randperm(len(chains)).split(32):
            optimizer.zero_grad()
            key_mask = positions[idx, None, None, :] if mask_padding else None
            pred = net(tokens[idx], key_mask=key_mask)
            error = F.mse_loss(pred[valid[idx]], targets[idx][valid[idx]])
            error.backward()
            optimizer.step()
    return net.eval()


def train(chains: list[Chain], epochs: int, seed: int) -> MiniFold:
    torch.manual_seed(seed)
    net = MiniFold()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(chains)):
            optimizer.zero_grad()
            error = loss(net, chains[idx])
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += error.item()
        schedule.step()
        print(f"Epoch {epoch + 1}/{epochs} loss {total / len(chains):.4f}", flush=True)
    return net.eval()


def checkpoint_data(model: MiniFold, chains: list[Chain]) -> dict:
    """Include training sequences so scored predictions can enforce held-out targets."""
    return {
        "size": model.size_name,
        "weights": {name: t.to("cpu", copy=True) for name, t in model.state_dict().items()},
        "training": [(c.name, c.sequence) for c in chains],
    }


def save_model(model: MiniFold, chains: list[Chain], path):
    torch.save(checkpoint_data(model, chains), path)
