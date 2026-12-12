import argparse
import random
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont enregistrées en PNG
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def find_color_dir(data_dir):
    """Cherche le dossier 'color' qui contient les classes Tomato."""
    for p in Path(data_dir).rglob("color"):
        if p.is_dir() and any(d.name.lower().startswith("tomato") for d in p.iterdir()):
            return p
    raise SystemExit(
        f"Dossier 'color' avec des classes Tomato introuvable dans '{data_dir}'. "
        "Téléchargez PlantVillage (voir README)."
    )


def split_data(color_dir):
    """Découpage stratifié 70 / 15 / 15 (graine 42), avant tout entraînement."""
    classes = sorted(
        d.name for d in color_dir.iterdir()
        if d.is_dir() and d.name.lower().startswith("tomato")
    )
    class_to_idx = {c: i for i, c in enumerate(classes)}

    paths, labels = [], []
    for c in classes:
        for f in (color_dir / c).glob("*.*"):
            paths.append(f)
            labels.append(class_to_idx[c])

    train_p, temp_p, train_y, temp_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=42)
    val_p, test_p, val_y, test_y = train_test_split(
        temp_p, temp_y, test_size=0.50, stratify=temp_y, random_state=42)

    print(len(classes), "classes")
    print(f"train {len(train_p)} | val {len(val_p)} | test {len(test_p)}")
    return classes, (train_p, train_y), (val_p, val_y), (test_p, test_y)


class LeafDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def make_resnet18(n_classes, device):
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net.to(device)


# --------------------------------------------------------------------------
# Entraînement et évaluation
# --------------------------------------------------------------------------
def train_model(net, train_dl, val_dl, n_val, device, lr, epochs, ckpt_path):
    """Entraîne le modèle et garde le meilleur point de contrôle (accuracy de validation)."""
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    best_acc = 0.0
    n_train = len(train_dl.dataset)

    for epoch in range(epochs):
        net.train()
        run_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(y)

        net.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                correct += (net(x).argmax(1) == y).sum().item()
        acc = correct / n_val
        print(f"Époque {epoch + 1}/{epochs} | loss moyenne {run_loss / n_train:.3f} | val acc {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(net.state_dict(), ckpt_path)

    net.load_state_dict(torch.load(ckpt_path, map_location=device))
    net.eval()
    return net


def evaluate(net, test_dl, classes, device, title):
    preds, trues = [], []
    net.eval()
    with torch.no_grad():
        for x, y in test_dl:
            preds += net(x.to(device)).argmax(1).cpu().tolist()
            trues += y.tolist()
    print(f"\n=== {title} ===")
    print("F1 macro :", round(f1_score(trues, preds, average="macro"), 3))
    print(classification_report(trues, preds, target_names=classes))
    return preds, trues


def save_confusion_matrix(trues, preds, classes, path, title):
    short = [c.replace("Tomato___", "").replace("Tomato_", "")[:18] for c in classes]
    cm = confusion_matrix(trues, preds)

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, rotation=60, ha="right")
    ax.set_yticks(range(len(short)))
    ax.set_yticklabels(short)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------
def save_gradcam_figures(net, test_p, test_y, tf_eval, classes, preds, device, out_dir):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    net.eval()
    cam = GradCAM(model=net, target_layers=[net.layer4[-1]])
    mean, std = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
    ds = LeafDataset(test_p, test_y, tf_eval)

    def draw(indices, fname, fig_size, font):
        fig, axes = plt.subplots(2, len(indices), figsize=fig_size, squeeze=False)
        for k, i in enumerate(indices):
            x, y = ds[i]
            inp = x.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(inp).argmax(1).item()
            heat = cam(input_tensor=inp, targets=None)[0]  # cible = classe prédite
            rgb = np.clip(x.permute(1, 2, 0).numpy() * std + mean, 0, 1)
            axes[0, k].imshow(rgb)
            axes[0, k].axis("off")
            axes[0, k].set_title(f"Réel : {classes[y][8:20]}", fontsize=font)
            axes[1, k].imshow(show_cam_on_image(rgb.astype(np.float32), heat, use_rgb=True))
            axes[1, k].axis("off")
            axes[1, k].set_title(f"Prédit : {classes[pred][8:20]}", fontsize=font)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close(fig)

    # 8 exemples aléatoires
    random.seed(0)
    idx = random.sample(range(len(ds)), 8)
    draw(idx, "gradcam_exemples.png", (20, 6), 8)

    # 8 premières erreurs
    errors = [i for i in range(len(ds)) if preds[i] != test_y[i]]
    print(len(errors), "erreurs sur le test (ResNet18 avec augmentation)")
    if errors:
        sel = errors[:8]
        draw(sel, "gradcam_erreurs.png", (2.5 * len(sel), 6), 7)


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Classification des maladies de la tomate")
    parser.add_argument("--data-dir", default="data", help="dossier contenant PlantVillage")
    parser.add_argument("--results-dir", default="results", help="dossier de sortie des figures")
    parser.add_argument("--workers", type=int, default=2, help="num_workers (mettre 0 sous Windows si erreur)")
    parser.add_argument("--skip-gradcam", action="store_true", help="ne pas générer Grad-CAM")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)
    if device == "cpu":
        print("Attention : l'entraînement sur CPU est très lent (plusieurs heures).")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    color_dir = find_color_dir(args.data_dir)
    print("Dossier des images :", color_dir)
    classes, (train_p, train_y), (val_p, val_y), (test_p, test_y) = split_data(color_dir)
    n_classes = len(classes)

    def loader(paths, labels, tf, shuffle):
        return DataLoader(LeafDataset(paths, labels, tf), batch_size=64,
                          shuffle=shuffle, num_workers=args.workers)

    # ---- 1. CNN de base (128x128, sans augmentation) ----
    tf_base = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    train_dl = loader(train_p, train_y, tf_base, True)
    val_dl = loader(val_p, val_y, tf_base, False)
    test_dl = loader(test_p, test_y, tf_base, False)

    cnn = SimpleCNN(n_classes).to(device)
    print(sum(p.numel() for p in cnn.parameters()), "paramètres (CNN de base)")
    cnn = train_model(cnn, train_dl, val_dl, len(val_p), device, lr=1e-3, epochs=10,
                      ckpt_path="best_cnn.pt")
    preds, trues = evaluate(cnn, test_dl, classes, device, "CNN de base (test)")
    save_confusion_matrix(trues, preds, classes, results_dir / "confusion_baseline.png",
                          "Matrice de confusion - CNN de base (test)")

    # ---- 2. ResNet18 avec augmentation (224x224) ----
    tf_train_aug = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_dl2 = loader(train_p, train_y, tf_train_aug, True)
    val_dl2 = loader(val_p, val_y, tf_eval, False)
    test_dl2 = loader(test_p, test_y, tf_eval, False)

    resnet = make_resnet18(n_classes, device)
    print(sum(p.numel() for p in resnet.parameters()), "paramètres (ResNet18)")
    resnet = train_model(resnet, train_dl2, val_dl2, len(val_p), device, lr=1e-4, epochs=8,
                         ckpt_path="best_resnet18.pt")
    preds2, _ = evaluate(resnet, test_dl2, classes, device, "ResNet18 avec augmentation (test)")

    # ---- 3. ResNet18 sans augmentation (ablation) ----
    train_dl3 = loader(train_p, train_y, tf_eval, True)
    resnet_noaug = make_resnet18(n_classes, device)
    resnet_noaug = train_model(resnet_noaug, train_dl3, val_dl2, len(val_p), device, lr=1e-4,
                               epochs=8, ckpt_path="best_resnet18_noaug.pt")
    evaluate(resnet_noaug, test_dl2, classes, device, "ResNet18 sans augmentation (test)")

    # ---- 4. Grad-CAM (modèle avec augmentation) ----
    if not args.skip_gradcam:
        save_gradcam_figures(resnet, test_p, test_y, tf_eval, classes, preds2, device, results_dir)

    print("\nTerminé. Poids : best_cnn.pt, best_resnet18.pt, best_resnet18_noaug.pt")
    print(f"Figures dans : {results_dir}/")


if __name__ == "__main__":
    main()
