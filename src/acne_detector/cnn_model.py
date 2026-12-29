"""Lightweight PyTorch CNN for 32x32 acne lesion crop classification."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class AcnePatchCNN(nn.Module):
    """Compact 3-block CNN tailored for 32x32 dermatological lesion crops."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(48, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(80, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TorchPatchClassifier:
    """CPU-friendly trainer and inference wrapper for AcnePatchCNN."""

    def __init__(
        self,
        num_classes: int = 4,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = torch.device("cpu")
        self.model = AcnePatchCNN(num_classes=num_classes).to(self.device)
        self.history: List[dict] = []

    @staticmethod
    def _to_tensor(patches: np.ndarray) -> torch.Tensor:
        # patches: (N, H, W, 3) uint8 or float32 in [0, 255]
        arr = patches.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.25
        arr = np.transpose(arr, (0, 3, 1, 2))
        return torch.from_numpy(arr)

    def fit(
        self,
        patches: np.ndarray,
        y: Sequence[int],
        class_weights: Optional[np.ndarray] = None,
    ) -> "TorchPatchClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        x_tensor = self._to_tensor(patches)
        y_tensor = torch.tensor(np.asarray(y, dtype=np.int64), dtype=torch.long)

        dataset = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        weight_t = (
            torch.tensor(class_weights, dtype=torch.float32, device=self.device)
            if class_weights is not None
            else None
        )
        criterion = nn.CrossEntropyLoss(weight=weight_t)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        self.history = []
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            correct = 0
            total = 0
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                # Lightweight flip augmentation during training
                if torch.rand(1).item() > 0.5:
                    bx = torch.flip(bx, dims=[3])
                if torch.rand(1).item() > 0.5:
                    bx = torch.flip(bx, dims=[2])

                optimizer.zero_grad()
                logits = self.model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * bx.size(0)
                correct += int((logits.argmax(dim=1) == by).sum().item())
                total += int(bx.size(0))

            scheduler.step()
            self.history.append(
                {
                    "epoch": epoch,
                    "loss": round(total_loss / max(1, total), 4),
                    "train_acc": round(correct / max(1, total), 4),
                }
            )
        return self

    @torch.no_grad()
    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        if len(patches) == 0:
            return np.empty((0, self.num_classes), dtype=np.float32)
        self.model.eval()
        x_tensor = self._to_tensor(patches).to(self.device)
        logits = self.model(x_tensor)
        probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    @torch.no_grad()
    def predict(self, patches: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(patches)
        if len(probs) == 0:
            return np.empty((0,), dtype=np.int64)
        return np.argmax(probs, axis=1)

    def save_weights(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)

    def load_weights(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
