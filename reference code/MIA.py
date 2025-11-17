import os
import pandas as pd
import argparse
from PIL import Image
import numpy as np
import random
from tqdm import tqdm
import json

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
from torchvision.models.resnet import ResNet18_Weights
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_recall_fscore_support,
    average_precision_score,
    roc_curve,
)

DEFAULT_DATA_DIR = "dataset/{dataset}/{subset}"
DEFAULT_SYN_DIR = "output_{dataset}_{method}/images_tr"
I2I_SYN_DIR = "output_{method}_i2i/images_tr"
LOG_PATH = "output_{dataset}_{method}/classifier_results.json"
ATTRIBUTES_FILE = "data/celeba/list_attr_celeba.txt"

DATASETS = {
    "celeba-ssmall": "CelebA_SSmall",
    "celeba-small": "CelebA_Small",
    "celeba-large": "CelebA_Large",
    "celeba-xlarge": "CelebA_XLarge",
    "celeba-xlarge2": "CelebA_XLarge2",
}


def parse_args():
    parser = argparse.ArgumentParser(description="CelebA Dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default="celeba-xlarge",
    )
    parser.add_argument(
        "--real_val_dir", type=str, default="data/celeba/img_align_celeba"
    )
    # parser.add_argument('--synthetic_train_dir', type=str, default=DEFAULT_SYN_DIR)
    parser.add_argument("--is_i2i", action="store_true", default=False)
    parser.add_argument("--method", type=str, default="lora_dp_large")
    parser.add_argument(
        "--identity_path", type=str, default="data/celeba/identity_CelebA.txt"
    )
    parser.add_argument("--use_real", action="store_true", default=False)
    parser.add_argument("--use_synthetic", action="store_true", default=False)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--log_path", type=str, default=LOG_PATH)
    args = parser.parse_args()
    return args


class CelebADataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        image = Image.open(img_name).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx]).float()

        return image, label


class CelebAAttributeDataset(Dataset):
    def __init__(
        self,
        image_paths,
        attributes_file,
        is_train=True,
        selected_attributes=None,
        transform=None,
    ):
        self.image_paths = image_paths
        self.transform = transform
        self.selected_attributes = selected_attributes

        # Load attributes
        self.attributes_df = pd.read_csv(
            attributes_file, delim_whitespace=True, header=1
        )
        self.image_filenames = [os.path.basename(p) for p in image_paths]

        self.classes = self.attributes_df.columns

        if is_train:
            self.attributes_df.index = self.attributes_df.index.str.replace(
                ".jpg", ".png"
            )
        self.attributes_df = self.attributes_df.loc[self.image_filenames]

        if self.selected_attributes:
            self.attributes_df = self.attributes_df[self.selected_attributes]

        self.labels = self.attributes_df.values
        self.labels = (self.labels + 1) / 2  # Convert from [-1, 1] to [0, 1]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        image = Image.open(img_name).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx]).float()
        return image, label


class CelebADatasetFromDirs(Dataset):
    def __init__(self, image_dir, label, identities, id_map, transform=None):
        self.image_paths = []
        self.labels = []
        self.mia_labels = []
        self.transform = transform
        self.id_map = id_map

        for identity in identities:
            subfolder = f"1_cele{identity}"
            subfolder_path = os.path.join(image_dir, subfolder)
            if not os.path.exists(subfolder_path):
                print(f"Warning: Subfolder {subfolder_path} does not exist.")
                continue
            for file_name in os.listdir(subfolder_path):
                if file_name.endswith(".png"):
                    self.image_paths.append(os.path.join(subfolder_path, file_name))
                    self.labels.append(id_map[identity])
                    self.mia_labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        image = Image.open(img_name).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        mia_label = self.mia_labels[idx]

        return image, label, mia_label


class Attacker(nn.Module):
    def __init__(self):
        super(Attacker, self).__init__()
        self.fc1 = nn.Linear(1, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


def train_attacker(
    attacker, train_loader, test_loader, criterion, optimizer, device, epochs=20
):
    best_acc, best_auc, best_tpr_1_fpr, best_tpr_10_fpr = 0, 0, 0, 0
    for epoch in range(epochs):
        running_loss = 0.0
        attacker.train()
        with tqdm(
            train_loader,
            desc=f"Training attacker (Epoch {epoch+1}/{epochs})",
            leave=False,
        ) as pbar:
            for inputs, labels in pbar:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = attacker(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                pbar.set_postfix({"Loss": running_loss / len(train_loader)})

        attacker.eval()
        with torch.no_grad():
            test_predictions, test_labels = [], []
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                prediction = attacker(inputs)
                test_predictions.extend(prediction.cpu().numpy())
                test_labels.extend(labels.cpu().numpy())

            test_predictions = torch.tensor(test_predictions)
            test_labels = torch.tensor(test_labels)

            auc_score = roc_auc_score(test_labels.ravel(), test_predictions.ravel())
            fpr, tpr, thresholds = roc_curve(
                test_labels.ravel(), test_predictions.ravel()
            )
            tpr_1_fpr = tpr[np.where(fpr >= 0.01)[0][0]] if np.any(fpr >= 0.01) else 0.0
            tpr_10_fpr = (
                tpr[np.where(fpr >= 0.10)[0][0]] if np.any(fpr >= 0.10) else 0.0
            )
            test_accuracy = (
                ((test_predictions > 0.5).float().squeeze() == test_labels)
                .float()
                .mean()
                .item()
            )

            pbar.set_postfix({"Test Accuracy": test_accuracy * 100})

            if auc_score > best_auc:
                best_acc = test_accuracy
                best_auc = auc_score
                best_tpr_1_fpr = tpr_1_fpr
                best_tpr_10_fpr = tpr_10_fpr

    return best_acc, best_auc, best_tpr_1_fpr, best_tpr_10_fpr


def membership_inference(attacker, losses, device):
    attacker.eval()
    with torch.no_grad():
        outputs = attacker(losses.unsqueeze(1).float().to(device))
    return outputs


def load_real_attributes(image_dir, attribute_file):
    image_paths = []

    for sub_foler in os.listdir(image_dir):
        subfolder_path = os.path.join(image_dir, sub_foler)
        for file_name in os.listdir(subfolder_path):
            if file_name.endswith(".png") or file_name.endswith(".jpg"):
                image_paths.append(os.path.join(subfolder_path, file_name))

    image_filenames = [os.path.basename(p).split(".")[0] for p in image_paths]
    labels = attribute_file.loc[image_filenames].values
    # print(f"Loaded {len(image_paths)} training images")
    return image_paths, labels


def load_syn_attributes(image_dir, real_paths, real_labels, num_syn_images=3):
    image_paths = []
    labels = []
    # print("Loading synthetic training images...")
    for file_name in os.listdir(image_dir):
        if file_name.endswith(".png") or file_name.endswith(".jpg"):
            image_paths.append(os.path.join(image_dir, file_name))
            identity, idx = file_name.split(".")[0].split("_")
            real_indices = [i for i, p in enumerate(real_paths) if identity in p]
            labels.append(real_labels[real_indices][int(idx) // num_syn_images])

    print(f"Loaded {len(image_paths)} training images")
    return image_paths, labels


def load_val_attributes(
    image_dir, identities, identity_df, train_image_paths, attribute_file
):
    image_paths = []
    labels = []
    train_image_files = {
        os.path.basename(path).replace(".png", ".jpg") for path in train_image_paths
    }

    for file_name in os.listdir(image_dir):
        if file_name.endswith(".jpg") and file_name not in train_image_files:
            identity = identity_df.get(file_name, None)
            if identity in identities:
                image_paths.append(os.path.join(image_dir, file_name))
    image_filenames = [os.path.basename(p).split(".")[0] for p in image_paths]
    labels = attribute_file.loc[image_filenames].values
    print(f"Loaded {len(image_paths)} validation images for identities {identities}")
    return image_paths, labels


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_identities(train_dir):
    identities = []
    for sub_dir in os.listdir(train_dir):
        if sub_dir.startswith("1_cele"):
            identity = int(sub_dir.replace("1_cele", ""))
            identities.append(identity)
    return identities


def hamming_score(y_true, y_pred):
    num_samples = len(y_true)
    total_correct = 0
    for true_labels, pred_labels in zip(y_true, y_pred):
        correct_labels = (true_labels == pred_labels).sum()
        total_correct += correct_labels
    hamming_score = total_correct / (num_samples * len(y_true[0]))
    return hamming_score


def generate_class_weights(class_series, class_labels):
    mlb = None
    n_samples = len(class_series)
    n_classes = len(class_series[0])
    class_count = [0] * n_classes
    for classes in class_series:
        for index in range(n_classes):
            if classes[index] != 0:
                class_count[index] += 1
    class_weights = [
        n_samples / (n_classes * freq) if freq > 0 else 1 for freq in class_count
    ]
    class_labels = range(len(class_weights)) if mlb is None else mlb.classes_
    return dict(zip(class_labels, class_weights))


def main(args):
    if args.use_synthetic:
        if args.is_i2i:
            args.method = f"{args.method}_i2i"
        print(f"Using method: {args.method}")
        args.synthetic_train_dir = DEFAULT_SYN_DIR.format(