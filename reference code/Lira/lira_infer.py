import argparse
import random
import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
from tqdm import tqdm
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
# Ensure models module is imported if you were using models.resnet18 directly
# from torchvision import models
from torch import nn
from networks import ResNet18 # Assuming your custom ResNet18 is in networks.py
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score # For multi-label metrics

# --- CelebA Specific Configuration ---
# !!! IMPORTANT: Define the attributes your CelebA models were trained on !!!
CELEBA_TARGET_ATTRIBUTES = ["Male", "Smiling", "Young"] # EXAMPLE: Replace with your actual list
# Example more extensive list:


DATASETS_ROOT_DIR = "/media/cys1102/StablePrivateLoRA/dataset/" # Main root for all datasets

DATASETS_SUBDIRS = { # Subdirectory names under DATASETS_ROOT_DIR
    "celeba-xlarge": "CelebA_XLarge", # Example, adjust to your CelebA folder name
    "fitz": "Fitz_ROI",
    "chexpert": "Chexpert", # Add if you use it
}
# --- End CelebA Configuration ---


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def args_parser():
    parser = argparse.ArgumentParser(
        description="Inference for N shadow models with extended metrics (CelebA Adapted)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="celeba-xlarge", # Default to CelebA for this version
        choices=["fitz", "celeba-xlarge", "chexpert"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--num_shadow", type=int, default=16, help="The number of shadow models"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="lora_celeba", # Example method name
        help="Method name (e.g., lora, dp, baseline), used for path construction",
    )
    parser.add_argument("--noise_multiplier", type=float, default=0.2, 
                        help="Noise multiplier if method is 'dp' (used in path construction)")
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for data loaders"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of workers for data loaders"
    )
    parser.add_argument(
        "--start", type=int, default=None, help="Start index of shadow models to process"
    )
    parser.add_argument(
        "--end", type=int, default=None, help="End index of shadow models to process"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Construct paths
    args.lira_path_base = f"./lira_{args.dataset}_{args.method}"
    args.ckpt_path_base = f"./lira_{args.dataset}_{args.method}" # Assuming ckpt path is same as LIRA output base

    if "dp" in args.method.lower(): # More robust check for DP in method name
        args.lira_path = args.lira_path_base + f"_nm{args.noise_multiplier}"
        args.ckpt_path = args.ckpt_path_base + f"_nm{args.noise_multiplier}"
    else:
        args.lira_path = args.lira_path_base
        args.ckpt_path = args.ckpt_path_base

    if args.start is None and args.end is not None:
        parser.error("--start should be specified together with --end")
    if args.start is not None and args.end is None:
        parser.error("--end should be specified together with --start")

    if args.dataset == "celeba-xlarge":
        args.target_attributes = CELEBA_TARGET_ATTRIBUTES
    else:
        args.target_attributes = None

    return args

# Adapted Dataset class for both single-label (Fitz) and multi-label (CelebA)
class UnifiedDataset(Dataset):
    def __init__(self, df, base_path, transform=None, is_celeba=False, target_attributes_list=None):
        self.df = df
        self.base_path = base_path # Base directory where images (like D_tr/...) are located
        self.transform = transform
        self.is_celeba = is_celeba
        self.target_attributes_list = target_attributes_list

        if 'file_path' not in self.df.columns:
            raise ValueError("DataFrame must contain 'file_path' column.")
        if self.is_celeba:
            if not self.target_attributes_list:
                raise ValueError("target_attributes_list must be provided for CelebA.")
            for attr in self.target_attributes_list:
                if attr not in self.df.columns:
                    raise ValueError(f"DataFrame missing CelebA target attribute column: {attr}. Available: {self.df.columns.tolist()}")
        elif 'target' not in self.df.columns: # For Fitz-like
             raise ValueError("DataFrame must contain 'target' column for non-CelebA datasets.")


    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.item()
        
        row = self.df.iloc[idx]
        # file_path in CSV is expected to be relative to base_path
        # e.g., base_path = ".../CelebA_XLarge/", file_path = "img_align_celeba_png/000001.jpg" OR "D_tr/identity/image.png"
        img_name = os.path.join(self.base_path, row["file_path"]) 
        try:
            image = Image.open(img_name).convert("RGB")
        except FileNotFoundError:
            print(f"FATAL ERROR: Image file not found at {img_name}")
            raise FileNotFoundError(f"Image file not found: {img_name}")
        
        if self.transform:
            image = self.transform(image)
        
        if self.is_celeba:
            # For CelebA, read attribute values and convert to a float tensor
            attribute_values = [float(row[attr]) for attr in self.target_attributes_list]
            label_tensor = torch.tensor(attribute_values, dtype=torch.float)
        else: # For Fitz, single integer target
            label_tensor = torch.tensor(int(row["target"]), dtype=torch.long)
            
        return image, label_tensor


def evaluate_model_performance(model, data_loader, device, is_celeba, num_outputs):
    model.eval()
    all_true_labels_list = []
    all_pred_outputs_list = [] # Store raw logits or probabilities

    with torch.no_grad():
        for images, labels_batch in data_loader:
            images, labels_batch = images.to(device), labels_batch.to(device)
            outputs = model(images) # Logits
            
            all_pred_outputs_list.append(outputs.cpu())
            all_true_labels_list.append(labels_batch.cpu())

    if not all_true_labels_list:
        print("Warning: Test loader was empty during evaluation.")
        return (0.0, 0.0, 0.0) if is_celeba else 0.0 # (SubsetAcc, F1, AvgAUC) or Acc

    all_true_labels_cat = torch.cat(all_true_labels_list, dim=0)
    all_pred_outputs_cat = torch.cat(all_pred_outputs_list, dim=0)

    if is_celeba:
        all_true_np = all_true_labels_cat.numpy().astype(int)
        all_pred_probs_np = torch.sigmoid(all_pred_outputs_cat).numpy()
        all_pred_binary_np = (all_pred_probs_np > 0.5).astype(int)

        subset_accuracy = accuracy_score(all_true_np, all_pred_binary_np) * 100 # Exact match ratio
        f1_micro = f1_score(all_true_np, all_pred_binary_np, average='micro', zero_division=0) * 100
        
        avg_auc_macro = 0.0
        if all_true_np.shape[0] > 0:
            try:
                per_attribute_aucs = []
                for i in range(num_outputs): # num_outputs is num_attributes for CelebA
                    if len(np.unique(all_true_np[:, i])) > 1:
                        attr_auc = roc_auc_score(all_true_np[:, i], all_pred_probs_np[:, i])
                        per_attribute_aucs.append(attr_auc)
                if per_attribute_aucs:
                    avg_auc_macro = np.mean(per_attribute_aucs) * 100
            except ValueError as e:
                print(f"Warning: Could not compute AUC for CelebA: {e}")
        return subset_accuracy, f1_micro, avg_auc_macro
    else: # Fitz (single-label accuracy)
        _, predicted_labels = torch.max(all_pred_outputs_cat.data, 1)
        total_samples = all_true_labels_cat.size(0)
        correct_samples = (predicted_labels == all_true_labels_cat).sum().item()
        accuracy = (correct_samples / total_samples) * 100 if total_samples > 0 else 0.0
        # For Fitz, F1 and AUC are not calculated in the original script, returning 0 for them.
        # If needed, they can be added here similarly to CelebA's AUC but for single-label.
        return accuracy, 0.0, 0.0 # Return Acc, F1 (dummy), AUC (dummy) for consistent tuple


if __name__ == "__main__":
    args = args_parser()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {args.device}")

    set_seed(args.seed)

    score_path = os.path.join(args.lira_path, "scores")
    os.makedirs(score_path, exist_ok=True)
    print(f"LIRA scores will be saved in: {score_path}")
    print(f"Model checkpoints expected from: {args.ckpt_path}")

    dataset_full_base_path = os.path.join(DATASETS_ROOT_DIR, DATASETS_SUBDIRS[args.dataset])
    
    clean_df_path = os.path.join(dataset_full_base_path, "clean.csv")
    canary_df_path = os.path.join(dataset_full_base_path, "canary.csv")

    if not os.path.exists(clean_df_path):
        raise FileNotFoundError(f"clean.csv not found at {clean_df_path}")
    if os.path.exists(canary_df_path): # Canary might be optional for some setups
        canary_df = pd.read_csv(canary_df_path)
        print(f"Loaded {len(canary_df)} canary samples.")
    else:
        print(f"Warning: canary.csv not found at {canary_df_path}. Proceeding without canaries for LIRA scores.")
        canary_df = pd.DataFrame() # Empty DataFrame

    clean_df = pd.read_csv(clean_df_path)
    
    # Split clean_df for test set, the rest (clean_train_df) is combined with canaries for LIRA scores
    # For CelebA, stratification on multi-label is complex. Using random split for test set.
    # For Fitz, can stratify on 'target' if it exists and is meaningful.
    stratify_col_clean = None
    if not args.dataset == "celeba-xlarge" and 'target' in clean_df.columns and clean_df['target'].nunique() > 1:
        stratify_col_clean = clean_df['target']
        
    clean_train_df, clean_test_df = train_test_split(
        clean_df, test_size=0.1, random_state=args.seed, stratify=stratify_col_clean
    )

    # full_df for LIRA score calculation combines clean_train_df and canary_df
    if not canary_df.empty:
        full_df_for_lira = pd.concat([clean_train_df, canary_df], ignore_index=True)
    else:
        full_df_for_lira = clean_train_df.copy()
    
    print(f"Full dataset size for LIRA score calculation: {len(full_df_for_lira)}")
    print(f"Test dataset size for model evaluation: {len(clean_test_df)}")


    is_celeba_dataset = (args.dataset == "celeba-xlarge")
    if is_celeba_dataset:
        if not args.target_attributes:
            raise ValueError("Target attributes must be defined for CelebA dataset.")
        # Ensure all attribute columns exist in the loaded dataframes for CelebA
        for df_check, name in [(full_df_for_lira, "full_df_for_lira"), (clean_test_df, "clean_test_df")]:
            for attr in args.target_attributes:
                if attr not in df_check.columns:
                    raise ValueError(f"Attribute '{attr}' missing in '{name}'. CSVs must contain these columns for CelebA.")
        num_output_nodes = len(args.target_attributes)
    else: # Fitz
        if 'target' not in full_df_for_lira.columns: raise ValueError("'target' column missing in full_df_for_lira for Fitz.")
        if 'target' not in clean_test_df.columns: raise ValueError("'target' column missing in clean_test_df for Fitz.")
        num_output_nodes = len(full_df_for_lira["target"].unique()) # Based on single integer target
    
    print(f"Model output nodes (attributes/classes): {num_output_nodes}")


    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), # Consistent simple normalization
    ])
    aug_transform = transforms.Compose([ # For LIRA's augmented scores
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(p=1.0), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # Dataset for LIRA score calculation
    lira_score_dataset = UnifiedDataset(
        df=full_df_for_lira,
        base_path=dataset_full_base_path, # Root for D_tr/..., img_align_celeba_png/...
        transform=transform, # Base transform
        is_celeba=is_celeba_dataset,
        target_attributes_list=args.target_attributes if is_celeba_dataset else None
    )
    lira_score_loader = DataLoader(
        lira_score_dataset,
        batch_size=args.batch_size, # Process in batches for efficiency
        shuffle=False, 
        num_workers=args.num_workers,
    )

    # Dataset for evaluating shadow models
    test_dataset_eval = UnifiedDataset(
        df=clean_test_df, 
        base_path=dataset_full_base_path, 
        transform=transform, # No augmentation for final test
        is_celeba=is_celeba_dataset,
        target_attributes_list=args.target_attributes if is_celeba_dataset else None
    )
    test_loader_eval = DataLoader(
        test_dataset_eval,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Metrics storage
    all_model_metrics = [] # Store tuples of (acc, f1, auc) or just (acc)

    start_id = args.start if args.start is not None else 0
    end_id = args.end if args.end is not None else args.num_shadow

    # Attempt to read training log (remains for comparison context)
    # ... (your log reading code can be here if desired) ...

    for idx in tqdm(range(start_id, end_id), desc="Processing shadow models"):
        print(f"\n--- Processing Shadow Model {idx} ---")

        # Instantiate model - ResNet18 is assumed to be adaptable via num_classes
        model = ResNet18(channel=3, num_classes=num_output_nodes) 
        
        checkpoint_file = os.path.join(args.ckpt_path, f"shadow_{idx}/best.pth")
        if not os.path.exists(checkpoint_file):
            print(f"Warning: Checkpoint for shadow model {idx} not found at {checkpoint_file}. Skipping.")
            continue

        try:
            state_dict = torch.load(checkpoint_file, map_location=args.device) # Removed weights_only for broader compatibility
        except Exception as e:
            print(f"Error loading state_dict for shadow model {idx} from {checkpoint_file}: {e}. Skipping.")
            continue
            
        if all(k.startswith("module.") for k in state_dict.keys()): # Adjusted for 'module.' prefix from DDP/DP
            print(f"Removing 'module.' prefix from state_dict keys for shadow model {idx}")
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        elif all(k.startswith("_module.") for k in state_dict.keys()): # For Opacus < 1.0 wrapped model
             print(f"Removing '_module.' prefix from state_dict keys for shadow model {idx}")
             state_dict = {k.replace("_module.", ""): v for k,v in state_dict.items()}

        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            print(f"Error loading state_dict into model for shadow {idx}: {e}. Trying strict=False.")
            try:
                model.load_state_dict(state_dict, strict=False)
            except RuntimeError as e2:
                print(f"Still error with strict=False for shadow {idx}: {e2}. Skipping model.")
                continue
        
        model.to(args.device)
        model.eval()

        # --- LIRA Score Calculation ---
        lira_scores_for_model_idx = []
        with torch.no_grad():
            for img_batch, labels_batch_lira in tqdm(lira_score_loader, desc=f"LIRA scores for shadow {idx}", leave=False):
                img_batch, labels_batch_lira = img_batch.to(args.device), labels_batch_lira.to(args.device)

                # 1. Score with original transform
                logits_orig = model(img_batch) # img_batch is already transformed by `transform`

                # 2. Score with aug_transform
                # Need to convert batch of tensors to PIL, apply aug_transform, then stack
                img_augmented_batch = torch.stack(
                    [aug_transform(transforms.ToPILImage()(single_img.cpu())) for single_img in img_batch]
                ).to(args.device)
                logits_aug = model(img_augmented_batch)

                # Calculate scores based on dataset type
                if is_celeba_dataset:
                    # Multi-label LIRA score adaptation
                    # Logits shape: [N, num_attributes], Labels shape: [N, num_attributes]
                    prob_orig = torch.sigmoid(logits_orig.detach())
                    true_prob_orig_per_attr = labels_batch_lira * prob_orig + (1 - labels_batch_lira) * (1 - prob_orig)
                    score_orig_per_attr = torch.log(true_prob_orig_per_attr + 1e-45) - torch.log(1 - true_prob_orig_per_attr + 1e-45)
                    final_score_orig = torch.sum(score_orig_per_attr, dim=1).cpu().numpy()

                    prob_aug = torch.sigmoid(logits_aug.detach())
                    true_prob_aug_per_attr = labels_batch_lira * prob_aug + (1 - labels_batch_lira) * (1 - prob_aug)
                    score_aug_per_attr = torch.log(true_prob_aug_per_attr + 1e-45) - torch.log(1 - true_prob_aug_per_attr + 1e-45)
                    final_score_aug = torch.sum(score_aug_per_attr, dim=1).cpu().numpy()
                else: # Fitz (single-label)
                    softmax_orig = torch.softmax(logits_orig.detach(), dim=1)
                    y_true_prob_orig = softmax_orig[torch.arange(labels_batch_lira.size(0)), labels_batch_lira]
                    final_score_orig = (torch.log(y_true_prob_orig + 1e-45) - torch.log(1 - y_true_prob_orig + 1e-45)).cpu().numpy()

                    softmax_aug = torch.softmax(logits_aug.detach(), dim=1)
                    y_true_prob_aug = softmax_aug[torch.arange(labels_batch_lira.size(0)), labels_batch_lira]
                    final_score_aug = (torch.log(y_true_prob_aug + 1e-45) - torch.log(1 - y_true_prob_aug + 1e-45)).cpu().numpy()
                
                lira_scores_for_model_idx.append(np.stack([final_score_orig, final_score_aug], axis=1))
        
        if lira_scores_for_model_idx:
            final_lira_scores_for_model = np.concatenate(lira_scores_for_model_idx, axis=0)
            np.save(os.path.join(score_path, f"score_{idx}.npy"), final_lira_scores_for_model)
            print(f"LIRA scores saved for shadow model {idx}. Shape: {final_lira_scores_for_model.shape}")
        else:
            print(f"No LIRA scores generated for shadow model {idx} (loader might be empty).")
        # --- End LIRA Score Calculation ---

        # --- Evaluate Model Performance on Test Set ---
        perf_metrics = evaluate_model_performance(model, test_loader_eval, args.device, is_celeba_dataset, num_output_nodes)
        all_model_metrics.append(perf_metrics) # Store the tuple of metrics

        if is_celeba_dataset:
            subset_acc, f1, avg_auc = perf_metrics
            print(f"Shadow {idx} - Test Metrics: Subset Acc: {subset_acc:.2f}%, Micro F1: {f1:.2f}%, Avg Attribute AUC: {avg_auc:.2f}%")
        else: # Fitz
            acc, _, _ = perf_metrics # Only accuracy is primary for Fitz here
            print(f"Shadow {idx} - Test Accuracy: {acc:.2f}%")
        # --- End Model Evaluation ---


    # --- Overall Summary ---
    num_models_processed = len(all_model_metrics)
    if num_models_processed > 0:
        print(f"\n--- Overall Inference Performance Summary ({args.dataset}) ---")
        print(f"Number of Shadow Models Successfully Processed: {num_models_processed}")

        if is_celeba_dataset:
            all_subset_accs = [m[0] for m in all_model_metrics]
            all_f1_micros = [m[1] for m in all_model_metrics]
            all_avg_aucs = [m[2] for m in all_model_metrics]
            
            print(f"Average Test Subset Accuracy: {np.mean(all_subset_accs):.2f}% +/- {np.std(all_subset_accs):.2f}%")
            print(f"Average Test Micro F1-Score: {np.mean(all_f1_micros):.2f}% +/- {np.std(all_f1_micros):.2f}%")
            print(f"Average Test Avg Attribute AUC: {np.mean(all_avg_aucs):.2f}% +/- {np.std(all_avg_aucs):.2f}%")
            
            results_to_save_summary = {
                "dataset": args.dataset, "method": args.method, "num_shadow_models": num_models_processed,
                "avg_subset_accuracy": np.mean(all_subset_accs), "std_subset_accuracy": np.std(all_subset_accs),
                "avg_micro_f1": np.mean(all_f1_micros), "std_micro_f1": np.std(all_f1_micros),
                "avg_attribute_auc": np.mean(all_avg_aucs), "std_attribute_auc": np.std(all_avg_aucs),
            }
        else: # Fitz
            all_accs_fitz = [m[0] for m in all_model_metrics]
            print(f"Average Test Accuracy: {np.mean(all_accs_fitz):.2f}% +/- {np.std(all_accs_fitz):.2f}%")
            results_to_save_summary = {
                 "dataset": args.dataset, "method": args.method, "num_shadow_models": num_models_processed,
                 "avg_accuracy": np.mean(all_accs_fitz), "std_accuracy": np.std(all_accs_fitz),
            }

        results_file_path = os.path.join(args.lira_path, f"inference_summary_metrics.txt") # Changed to .txt for readability
        with open(results_file_path, "w") as f:
            for key, value in results_to_save_summary.items():
                if isinstance(value, float):
                    f.write(f"{key}: {value:.4f}\n")
                else:
                    f.write(f"{key}: {value}\n")
            f.write("\n--- Individual Model Metrics ---\n")
            for i, metrics_tuple in enumerate(all_model_metrics):
                actual_model_idx = start_id + i
                if is_celeba_dataset:
                    f.write(f"Shadow Model {actual_model_idx}: SubsetAcc={metrics_tuple[0]:.2f}%, F1={metrics_tuple[1]:.2f}%, AvgAUC={metrics_tuple[2]:.2f}%\n")
                else:
                    f.write(f"Shadow Model {actual_model_idx}: Acc={metrics_tuple[0]:.2f}%\n")

        print(f"Summary results saved to {results_file_path}")
    else:
        print("No shadow models were successfully processed. No summary to generate.")