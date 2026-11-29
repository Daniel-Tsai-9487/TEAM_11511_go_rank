"""模型架構。GoRankResNet 照抄官方 AICup-2026-Tutorial 的 network.py（授權允許修改與散布）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class MoveRankNet(nn.Module):
    """逐手棋力模型：輸入 (B, 30, 19, 19) 的逐手特徵，輸出 (B, 10)。
    head 串接全盤平均特徵與「本手落點」的特徵（以本手位置平面加權求和取得，
    對稱增強後仍指向正確位置）。"""

    def __init__(self, in_channels=30, num_channels=128, num_blocks=8, num_classes=10,
                 played_plane=26, phase_plane=29, global_planes=(), global_scale=()):
        super().__init__()
        self.played_plane = played_plane
        self.phase_plane = phase_plane
        # 晚期融合：global_planes 是整張相同的常數平面（例如執色、對局進度），
        # 不進卷積（輸入端設為 0），改取其數值和卷積特徵串接後進全連接層；預設為空，與正式模型相同。
        # global_scale：各常數平面的除數，沒給時對局進度除以 255、其餘除以 1
        self.global_planes = list(global_planes)
        self.global_scale = list(global_scale) or [255.0 if p == phase_plane else 1.0 for p in self.global_planes]
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.fc = nn.Linear(2 * num_channels + len(self.global_planes), 256)
        self.fc_2 = nn.Linear(256, num_classes)

    def embed(self, x):
        """x 為 uint8 轉成的 float；回傳 (B, 2C) 的逐手 embedding（不含晚期融合的常數）。"""
        played = x[:, self.played_plane:self.played_plane + 1]
        x = x.clone()
        x[:, self.phase_plane] = x[:, self.phase_plane] / 255.0
        if self.global_planes:
            x[:, self.global_planes] = 0
        f = self.layers(F.relu(self.bn_in(self.conv_in(x))))
        gap = f.mean(dim=(2, 3))
        at_move = (f * played).sum(dim=(2, 3))
        return torch.cat([gap, at_move], dim=1)

    def forward(self, x):
        h = self.embed(x)
        if self.global_planes:
            g = x[:, self.global_planes, 0, 0].float()  # 常數平面取任一格即可
            scale = torch.tensor(self.global_scale, device=x.device)
            h = torch.cat([h, (g / scale).to(h.dtype)], dim=1)
        return self.fc_2(F.relu(self.fc(h)))


class MoveMLP(nn.Module):
    """逐手模型的全連接版本（對照實驗：棋盤一開始就接全連接層的效果）。
    輸入與 MoveRankNet 相同的 (B, 30, 19, 19) 逐手特徵，攤平後直接進全連接層，沒有卷積；
    對局進度平面同樣除以 255。keep_planes 可在攤平前真正移除指定平面；None 維持完整輸入與
    舊 checkpoint 相容。預設 30 × 361 → 256 → 256 → 10，約 284 萬參數（正式卷積版約 306 萬）。"""

    def __init__(self, in_channels=30, hidden=256, layers=2, num_classes=10, phase_plane=29,
                 keep_planes=None):
        super().__init__()
        self.phase_plane = phase_plane
        if keep_planes is None:
            self.register_buffer("keep_planes", None, persistent=False)
            input_channels = in_channels
        else:
            keep = torch.as_tensor(keep_planes, dtype=torch.long)
            if keep.ndim != 1 or len(keep) == 0:
                raise ValueError("keep_planes 必須是一維且至少保留一張平面")
            if keep.min().item() < 0 or keep.max().item() >= in_channels:
                raise ValueError(f"keep_planes 必須介於 0 和 {in_channels - 1}")
            if len(torch.unique(keep)) != len(keep):
                raise ValueError("keep_planes 不可包含重複索引")
            self.register_buffer("keep_planes", keep, persistent=False)
            input_channels = len(keep)
        dims = [input_channels * 19 * 19] + [hidden] * layers
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = x.clone()
        x[:, self.phase_plane] = x[:, self.phase_plane] / 255.0
        if self.keep_planes is not None:
            x = x.index_select(1, self.keep_planes)
        h = x.reshape(len(x), -1)
        for layer in self.hidden:
            h = F.relu(layer(h))
        return self.out(h)


class GoRankResNet(nn.Module):
    """官方 baseline：輸入 (B, 500, 19, 19)，輸出 (B, 10)。"""

    def __init__(self, in_channels=500, num_channels=256, num_blocks=20, num_classes=10):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.conv_in2 = nn.Conv2d(num_channels, 6, kernel_size=1)
        self.bn_in2 = nn.BatchNorm2d(6)
        self.fc = nn.Linear(6 * 19 * 19, 2 * 19 * 19)
        self.dropout = nn.Dropout(p=0.5)
        self.fc_2 = nn.Linear(2 * 19 * 19, num_classes)

    def forward(self, x):
        out = F.relu(self.bn_in(self.conv_in(x)))
        out = self.layers(out)
        out = F.relu(self.bn_in2(self.conv_in2(out)))
        out = out.reshape(out.size(0), -1)  # 官方用 view；channels_last 下需 reshape，數值順序相同
        out = F.relu(self.fc(out))
        out = self.dropout(out)
        return self.fc_2(out)
