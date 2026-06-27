import argparse
import math
import os
import random

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def generate_directional_tactile_sample(size=64, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    x_c = float(rng.uniform(18.0, 30.0))
    y_c = float(rng.uniform(22.0, 38.0))
    sigma_major = float(rng.uniform(8.0, 12.0))
    sigma_minor = float(rng.uniform(2.0, 3.5))
    amplitude = 1.0

    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float32),
        np.arange(size, dtype=np.float32),
        indexing="ij",
    )
    dx = xx - x_c
    # 采用数学坐标系里 y 轴向上的约定，使标签旋转方向和图像旋转保持一致。
    dy = y_c - yy

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_rot = dx * cos_t + dy * sin_t
    y_rot = -dx * sin_t + dy * cos_t

    ellipse = np.exp(
        -(
            (x_rot**2) / (2.0 * sigma_major**2)
            + (y_rot**2) / (2.0 * sigma_minor**2)
        )
    )
    asymmetry = 1.0 + 0.55 * np.tanh(x_rot / (0.7 * sigma_major + 1e-6))
    # 叠加轻微的传感器固定纹理，模拟坐标系相关的偏置。
    sensor_pattern = (
        1.0
        + 0.18 * ((xx / max(size - 1, 1)) - 0.5)
        + 0.08 * np.sin((2.0 * math.pi * yy) / max(size, 1))
    )
    noise = rng.normal(0.0, 0.02, size=(size, size)).astype(np.float32)

    image = amplitude * ellipse * asymmetry * sensor_pattern + noise
    image = np.clip(image, 0.0, None)
    image = image / (float(image.max()) + 1e-6)
    image = image.astype(np.float32)[None, :, :]

    target = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    return image, target, theta


def rotate_direction_vector(vec, alpha):
    vec = torch.as_tensor(vec, dtype=torch.float32)
    cos_a = math.cos(alpha)
    sin_a = math.sin(alpha)
    rot = torch.tensor(
        [[cos_a, -sin_a], [sin_a, cos_a]],
        dtype=vec.dtype,
    )
    if vec.ndim == 1:
        return rot @ vec
    return vec @ rot.T


class DirectionalTactileDataset(Dataset):
    def __init__(self, n_samples, augment_rotation=False, seed=0):
        self.n_samples = int(n_samples)
        self.augment_rotation = bool(augment_rotation)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.images = []
        self.targets = []

        for _ in range(self.n_samples):
            image, target, _ = generate_directional_tactile_sample(size=64, rng=self.rng)
            self.images.append(torch.from_numpy(image))
            self.targets.append(torch.from_numpy(target))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        image = self.images[index].clone().float()
        target = self.targets[index].clone().float()

        if self.augment_rotation:
            k = int(self.rng.integers(0, 4))
            alpha = k * math.pi / 2.0
            image = torch.rot90(image, k, dims=[1, 2])
            target = rotate_direction_vector(target, alpha)

        return image, target


class DirectionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.head(self.features(x))


def normalize_direction(vec):
    return vec / (vec.norm(dim=1, keepdim=True) + 1e-8)


def direction_error_deg(pred_vec, target_vec):
    pred_vec = normalize_direction(pred_vec)
    target_vec = normalize_direction(target_vec)
    cos_sim = (pred_vec * target_vec).sum(dim=1)
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    err_rad = torch.acos(cos_sim)
    err_deg = err_rad * 180.0 / math.pi
    return float(err_deg.mean().item())


def train_model(model, train_loader, device, epochs=20, lr=1e-3):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = normalize_direction(model(images))
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += float(loss.item()) * batch_size
            total += batch_size

        mean_loss = running_loss / max(total, 1)
        print(f"第 {epoch + 1}/{epochs} 轮 - 训练损失: {mean_loss:.6f}")


@torch.no_grad()
def evaluate_rotation_errors(model, test_dataset, device, angles=[0, 90, 180, 270]):
    model.eval()
    loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    results = {}

    for angle in angles:
        k = angle // 90
        alpha = k * math.pi / 2.0
        preds_all = []
        targets_all = []

        for images, targets in loader:
            images = torch.rot90(images, k, dims=[2, 3]).to(device)
            targets = rotate_direction_vector(targets, alpha).to(device)
            preds = model(images)
            preds_all.append(preds.cpu())
            targets_all.append(targets.cpu())

        preds_all = torch.cat(preds_all, dim=0)
        targets_all = torch.cat(targets_all, dim=0)
        results[angle] = direction_error_deg(preds_all, targets_all)

    return results


def format_results_table(baseline_errors, augmented_errors):
    lines = [
        "旋转角度 | 标准 CNN 误差（度） | 旋转增强 CNN 误差（度）"
    ]
    for angle in [0, 90, 180, 270]:
        lines.append(
            f"{angle:<14} | {baseline_errors[angle]:<24.2f} | {augmented_errors[angle]:.2f}"
        )
    return "\n".join(lines)


def save_results_table(baseline_errors, augmented_errors, path):
    text = format_results_table(baseline_errors, augmented_errors)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def plot_rotation_errors(baseline_errors, augmented_errors, path):
    angles = [0, 90, 180, 270]
    baseline_vals = [baseline_errors[angle] for angle in angles]
    augmented_vals = [augmented_errors[angle] for angle in angles]

    plt.figure(figsize=(8, 5))
    plt.plot(angles, baseline_vals, marker="o", label="标准 CNN")
    plt.plot(angles, augmented_vals, marker="o", label="旋转增强 CNN")
    plt.xlabel("旋转角度（度）")
    plt.ylabel("平均方向误差（度）")
    plt.title("触觉方向预测的旋转泛化对比")
    plt.xticks(angles)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="触觉方向预测中的旋转泛化对比实验。"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def ensure_output_dir():
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    args = parse_args()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_output_dir()

    train_dataset_base = DirectionalTactileDataset(
        n_samples=args.train_samples,
        augment_rotation=False,
        seed=args.seed,
    )
    train_dataset_aug = DirectionalTactileDataset(
        n_samples=args.train_samples,
        augment_rotation=True,
        seed=args.seed,
    )
    test_dataset = DirectionalTactileDataset(
        n_samples=args.test_samples,
        augment_rotation=False,
        seed=args.seed + 1,
    )

    train_loader_base = DataLoader(
        train_dataset_base,
        batch_size=args.batch_size,
        shuffle=True,
    )
    train_loader_aug = DataLoader(
        train_dataset_aug,
        batch_size=args.batch_size,
        shuffle=True,
    )

    baseline_model = DirectionCNN().to(device)
    augmented_model = DirectionCNN().to(device)

    print(f"使用设备: {device}")
    print("开始训练标准 CNN...")
    train_model(
        baseline_model,
        train_loader_base,
        device,
        epochs=args.epochs,
        lr=args.lr,
    )

    print("开始训练旋转增强 CNN...")
    train_model(
        augmented_model,
        train_loader_aug,
        device,
        epochs=args.epochs,
        lr=args.lr,
    )

    baseline_errors = evaluate_rotation_errors(baseline_model, test_dataset, device)
    augmented_errors = evaluate_rotation_errors(augmented_model, test_dataset, device)

    result_path = os.path.join(output_dir, "results.txt")
    plot_path = os.path.join(output_dir, "rotation_error_comparison.png")
    save_results_table(baseline_errors, augmented_errors, result_path)
    plot_rotation_errors(baseline_errors, augmented_errors, plot_path)

    print(f"\n结果已保存到: {result_path}")
    print(f"图像已保存到: {plot_path}")


if __name__ == "__main__":
    main()
