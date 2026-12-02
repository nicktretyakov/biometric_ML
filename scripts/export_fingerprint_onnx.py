import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image


class FingerprintEmbedder(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(
            nn.Linear(576, 256),
            nn.Hardswish(),
            nn.Linear(256, embedding_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        emb = self.head(x)
        return F.normalize(emb, p=2, dim=1)


class FingerprintDataset(Dataset):
    def __init__(self, root_dir: str = "./SOCOFing/Real", synthetic_classes: int = 50):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomRotation(15),
            transforms.RandomAffine(0, translate=(0.08, 0.08)),
            transforms.ToTensor(),
        ])

        if os.path.exists(root_dir):
            print(f"[Info] Загрузка реального датасета SOCOFing из {root_dir}...")
            for fname in os.listdir(root_dir):
                if fname.lower().endswith((".bmp", ".png", ".jpg")):
                    subject_id = int(fname.split("__")[0]) - 1
                    self.samples.append((os.path.join(root_dir, fname), subject_id))
            self.num_classes = max(s[1] for s in self.samples) + 1
            self.is_synthetic = False
        else:
            print("[Info] Папка SOCOFing не найдена. Используем синтетический генератор гребней...")
            self.num_classes = synthetic_classes
            for class_id in range(synthetic_classes):
                for _ in range(10):
                    self.samples.append((None, class_id))
            self.is_synthetic = True

    def __len__(self):
        return len(self.samples)

    def _generate_synthetic_tensor(self, class_id: int) -> torch.Tensor:
        size = 224
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        seed = (class_id + 1) * 0.37
        cx = size * (0.45 + (seed % 0.1))
        cy = size * (0.50 + ((seed * 3) % 0.1))

        dx = (x - cx) * 1.15
        dy = (y - cy) * 0.85
        dist = torch.sqrt(dx * dx + dy * dy)
        distortion = torch.sin(x * 0.06 + seed) * 4.0 + torch.cos(y * 0.06) * 4.0

        wave = torch.sin((dist + distortion) * 0.45)
        noise = torch.randn(size, size) * 0.15
        img = torch.clamp(0.5 + wave * 0.35 + noise, 0.0, 1.0)
        return img.unsqueeze(0).repeat(3, 1, 1)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        if self.is_synthetic:
            return self._generate_synthetic_tensor(label), label

        img = Image.open(path).convert("L")
        return self.transform(img), label


def train_and_export(output_path: str = "models/mobilenetv3-fingerprint.onnx", epochs: int = 5):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FingerprintDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = FingerprintEmbedder(embedding_dim=128).to(device)
    classifier = nn.Linear(128, dataset.num_classes, bias=False).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(classifier.parameters()), lr=1e-3
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            embeddings = model(imgs)
            logits = F.linear(embeddings, F.normalize(classifier.weight)) * 16.0
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {total_loss / len(loader):.4f}")

    model.eval().cpu()
    dummy_input = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch_size"}, "embedding": {0: "batch_size"}},
    )

    file_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n[Готово] Модель сохранена в {output_path} (Размер: {file_mb:.2f} МБ)")


if __name__ == "__main__":
    train_and_export()
