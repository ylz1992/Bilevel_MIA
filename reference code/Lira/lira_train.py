import os
import pandas as pd
import argparse
from PIL import Image
import numpy as np
import random
from tqdm import tqdm
import torch
import torch.nn as nn
import json
from torch.utils.data import Dataset, DataLoader, Subset
from torch import multiprocessing as mp
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score 

from opacus import GradSampleModule 
from opacus.utils.batch_memory_manager import BatchMemoryManager
import dpsgd_utils 
from utils import in_out_split_noisy 

from networks import ResNet18


CELEBA_TARGET_ATTRIBUTES = ["Male", "Smiling", "Young"]


DATASETS_BASE_DIRS = "dataset"

DATASETS_SUBDIRS = { 
    "celeba-xlarge": "CelebA_XLarge",
    "fitz": "Fitz_ROI",
    "chexpert": "Chexpert", 
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="LiRA Training with DP-SGD and Multi-GPU (CelebA Adapted)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="chexpert", 
        choices=["fitz", "celeba-xlarge", "chexpert"], 
    )
    parser.add_argument("--method", type=str, default="dp_celeba") 
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--delta", type=float, default=1e-3) 
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--noise_multiplier", type=float, default=0.5) 
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--augmult_factor", type=int, default=0, help="Augmentation multiplicity for DP (0 means no explicit repeat)")
    parser.add_argument("--num_shadow", type=int, default=16)
    parser.add_argument("--num_canaries", type=int, default=100) 
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir = f"./lira_{args.dataset}_{args.method}"
    if args.method.startswith("dp"): 
        args.output_dir += f"_nm{args.noise_multiplier}"
    
    if args.dataset == "celeba-xlarge":
        args.target_attributes = CELEBA_TARGET_ATTRIBUTES
    else:
        args.target_attributes = None 
    return args


class MultiLabelDataset(Dataset): 
    def __init__(self, df, base_path, transform=None, is_celeba=False, target_attributes_list=None):
        self.df = df
        self.base_path = base_path
        self.transform = transform
        self.is_celeba = is_celeba
        self.target_attributes_list = target_attributes_list

        if 'file_path' not in self.df.columns:
            raise ValueError("DataFrame must contain 'file_path' column.")
        if self.is_celeba and not self.target_attributes_list:
            raise ValueError("target_attributes_list must be provided for CelebA.")
        if self.is_celeba:
            for attr in self.target_attributes_list:
                if attr not in self.df.columns:
                    raise ValueError(f"DataFrame missing target attribute column for CelebA: {attr}")
        elif 'target' not in self.df.columns and not self.is_celeba : # For Fitz-like datasets
             raise ValueError("DataFrame must contain 'target' column for non-CelebA datasets.")


    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.item()

        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_path, row["file_path"])
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            print(f"FATAL ERROR: Image not found at {img_path}")
            raise 
        
        if self.transform:
            image = self.transform(image)

        if self.is_celeba:
            attribute_values = [float(row[attr]) for attr in self.target_attributes_list]
            label_tensor = torch.tensor(attribute_values, dtype=torch.float)
        else: 
            label_tensor = torch.tensor(int(row["target"]), dtype=torch.long) 
            
        return image, label_tensor


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False 


def prepare_lira_files(args, clean_train_df, canary_df):
    """
    Prepares data splits for LiRA shadow models.
    For CelebA, uses the single integer 'target' column from CSV for splitting logic,
    while the model trains on multi-label attributes.
    """
    if args.dataset == "celeba-xlarge" and 'target' not in clean_train_df.columns:
        raise ValueError("For CelebA, clean_train_df must have an integer 'target' column for LiRA splitting logic.")
    if args.dataset == "celeba-xlarge" and 'target' not in canary_df.columns:
        raise ValueError("For CelebA, canary_df must have an integer 'target' column for LiRA splitting logic.")

    full_df = pd.concat([clean_train_df, canary_df], ignore_index=True)
    clean_targets_for_splitting = clean_train_df["target"].tolist()
    num_canaries = len(canary_df)
    
    if args.num_canaries > 0 and num_canaries != args.num_canaries: 
         print(f"Warning: Expected {args.num_canaries} canaries, got {num_canaries}. Using actual count.")

    noisy_targets, shadow_in_indices, canary_indices = in_out_split_noisy(
        clean_train_ys=clean_targets_for_splitting, 
        seed=args.seed,
        num_shadow=args.num_shadow,
        num_canaries=num_canaries 
    )

    os.makedirs(args.output_dir, exist_ok=True)
    indices_path = os.path.join(args.output_dir, "indices")
    os.makedirs(indices_path, exist_ok=True)
    
    np.save(
        os.path.join(args.output_dir, "noisy_targets.npy"),
        np.array(full_df["target"].tolist()),
    )
    if canary_indices is not None and len(canary_indices) > 0:
        np.save(
            os.path.join(args.output_dir, "canary_indices.npy"), np.array(canary_indices)
        )
    for exp_id in range(args.num_shadow):
        np.save(
            os.path.join(indices_path, f"indice_{exp_id}.npy"),
            shadow_in_indices[exp_id].numpy(), # Assuming it's a tensor
        )
    print(f"LiRA indices and noisy targets saved to {args.output_dir}")
    return shadow_in_indices, full_df


def get_preparation(args, full_dataset_obj, shadow_in_indices_list, shadow_idx):
    device = f"cuda:{torch.cuda.current_device()}" 
    

    train_subset_indices = shadow_in_indices_list[shadow_idx]
    train_dataset_subset = Subset(full_dataset_obj, train_subset_indices) 
    train_loader = DataLoader(
        train_dataset_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True 
    )

    if args.dataset == "celeba-xlarge":
        num_output_nodes = len(args.target_attributes)
        criterion = nn.BCEWithLogitsLoss(reduction="mean")
    else: 
        num_output_nodes = len(full_dataset_obj.df["target"].unique())
        criterion = nn.CrossEntropyLoss(reduction="mean")

    model = ResNet18(channel=3, num_classes=num_output_nodes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    privacy_engine = None
    if args.method.startswith("dp"): 
        from opacus.validators import ModuleValidator
        if not ModuleValidator.is_valid(model):
            print(f"Warning: Model for shadow {shadow_idx} is not valid for Opacus, attempting to fix...")
            model = ModuleValidator.fix(model)
            model = model.to(device) 
            print(f"Model for shadow {shadow_idx} fixed for Opacus.")

        privacy_engine = dpsgd_utils.PrivacyEngineAugmented(GradSampleModule.GRAD_SAMPLERS) 
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=args.noise_multiplier,
            max_grad_norm=args.max_grad_norm,
            poisson_sampling=True, 
        )
        print(f"Shadow {shadow_idx} - DP Enabled. Sigma={optimizer.noise_multiplier}, Max Grad Norm={args.max_grad_norm}")
    else:
        print(f"Shadow {shadow_idx} - Training without DP")

    return train_loader, model, optimizer, criterion, privacy_engine


def train_shadow_model(
    rank, args, shadow_indices_list_for_gpu, 
    full_dataset_obj, 
    shadow_in_indices_all_models, 
    test_loader_obj
):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    print(f"Process {rank} (GPU {torch.cuda.current_device()}) handling shadows {shadow_indices_list_for_gpu}")

    for shadow_idx in shadow_indices_list_for_gpu:
        print(f"GPU {rank}: Preparing shadow model {shadow_idx}")
        train_loader, model, optimizer, criterion, privacy_engine = get_preparation(
            args, full_dataset_obj, shadow_in_indices_all_models, shadow_idx
        )
        
        if hasattr(train_loader.dataset, 'indices'):
             print(f"Shadow {shadow_idx} - Train Subset Size: {len(train_loader.dataset.indices)}")
        else: 
             print(f"Shadow {shadow_idx} - Train Dataset type: {type(train_loader.dataset)} - Full size: {len(train_loader.dataset)}")


        best_metric = 0.0
        output_shadow_dir = os.path.join(args.output_dir, f"shadow_{shadow_idx}")
        os.makedirs(output_shadow_dir, exist_ok=True)

        augmult = dpsgd_utils.AugmentationMultiplicity(
            args.augmult_factor if args.augmult_factor > 0 else 1
        )
        ema_model = None
        if args.method == "dp":
            model.GRAD_SAMPLERS[nn.Conv2d] = augmult.augmented_compute_conv_grad_sample
            model.GRAD_SAMPLERS[nn.Linear] = (
                augmult.augmented_compute_linear_grad_sample
            )
            model.GRAD_SAMPLERS[nn.GroupNorm] = (
                augmult.augmented_compute_group_norm_grad_sample
            )
            ema_model = dpsgd_utils.create_ema(model)
        num_true_updates = 0

        for epoch in tqdm(range(1, args.epochs + 1), desc=f"Shadow {shadow_idx} on GPU {rank}"):
            model.train()
            epoch_loss_sum = 0.0
            
            if args.method == "dp":
                with BatchMemoryManager(
                    data_loader=train_loader,
                    max_physical_batch_size=128,
                    optimizer=optimizer,
                ) as optimized_train_loader:
                    for batch_xs, batch_ys in optimized_train_loader:
                        batch_xs, batch_ys = batch_xs.to(device), batch_ys.to(device)
                        original_batch_size = batch_xs.size(0)

                        optimizer.zero_grad(set_to_none=True)
                        if args.augmult_factor > 0:
                            batch_xs = torch.repeat_interleave(
                                batch_xs, repeats=args.augmult_factor, dim=0
                            )
                            batch_ys = torch.repeat_interleave(
                                batch_ys, repeats=args.augmult_factor, dim=0
                            )
                            aug_transform = transforms.Compose(
                                [
                                    transforms.RandomCrop(64, padding=4),
                                    transforms.RandomHorizontalFlip(),
                                ]
                            )
                            batch_xs = torch.stack([aug_transform(x) for x in batch_xs])
                        outputs = model(batch_xs)
                        loss = criterion(outputs, batch_ys)
                        loss.backward()

                        will_update = not optimizer._check_skip_next_step(
                            pop_next=False
                        )
                        optimizer.step()
                        if will_update and ema_model is not None:
                            num_true_updates += 1
                            dpsgd_utils.update_ema(model, ema_model, num_true_updates)
            else:
                for batch_xs, batch_ys in train_loader:
                    batch_xs, batch_ys = batch_xs.to(device), batch_ys.to(device)
                    optimizer.zero_grad()
                    outputs = model(batch_xs)
                    loss = criterion(outputs, batch_ys)
                    loss.backward()
                    
                    optimizer.step()
                    epoch_loss_sum += loss.item()

                    if args.method.startswith("dp") and will_update and ema_model is not None:
                        num_true_updates += 1
                        dpsgd_utils.update_ema(model, ema_model, num_true_updates)
            

            # Evaluation
            model_to_eval = ema_model if ema_model is not None and args.method.startswith("dp") else model
            model_to_eval.eval()
            
            all_true_labels_list_eval = []
            all_pred_outputs_eval = [] 

            with torch.no_grad():
                for images_eval, labels_eval in test_loader_obj: 
                    images_eval, labels_eval = images_eval.to(device), labels_eval.to(device)
                    outputs_eval = model_to_eval(images_eval) 
                    
                    all_pred_outputs_eval.append(outputs_eval.cpu())
                    all_true_labels_list_eval.append(labels_eval.cpu())
            
            current_epoch_metric = 0.0
            if not all_true_labels_list_eval:
                print(f"Warning: Shadow {shadow_idx} Epoch {epoch} - Test loader was empty.")
            else:
                all_true_labels_cat_eval = torch.cat(all_true_labels_list_eval, dim=0)
                all_pred_outputs_cat_eval = torch.cat(all_pred_outputs_eval, dim=0)
                
                if args.dataset == "celeba-xlarge":
                    pred_probs_celeba = torch.sigmoid(all_pred_outputs_cat_eval)
                    preds_binary_celeba = (pred_probs_celeba > 0.5).numpy().astype(int)
                    true_labels_np_celeba = all_true_labels_cat_eval.numpy().astype(int)
                    current_epoch_metric = f1_score(true_labels_np_celeba, preds_binary_celeba, average="micro", zero_division=0)
                    metric_name_for_print = "Micro F1"
                else: 
                    _, predicted_fitz = torch.max(all_pred_outputs_cat_eval.data, 1)
                    total_fitz = all_true_labels_cat_eval.size(0)
                    correct_fitz = (predicted_fitz == all_true_labels_cat_eval).sum().item()
                    current_epoch_metric = correct_fitz / total_fitz if total_fitz > 0 else 0.0
                    metric_name_for_print = "Accuracy"
            
            avg_epoch_loss_print = epoch_loss_sum / len(train_loader) if len(train_loader) > 0 else 0.0
            print(f"  Shadow {shadow_idx} Epoch {epoch}/{args.epochs} | Loss: {avg_epoch_loss_print:.4f} | Eval {metric_name_for_print}: {current_epoch_metric:.4f}")

            if current_epoch_metric > best_metric:
                best_metric = current_epoch_metric
                state_dict_to_save = model_to_eval.state_dict()
                torch.save(state_dict_to_save, os.path.join(output_shadow_dir, "best.pth"))
                print(f"    ---> New best {metric_name_for_print}: {best_metric:.4f} for shadow {shadow_idx}. Model saved.")

        final_epsilon_val = None
        if args.method.startswith("dp") and privacy_engine is not None:
            try:
                final_epsilon_val = privacy_engine.get_epsilon(delta=args.delta)
                print(f"Shadow {shadow_idx} - Final Epsilon: {final_epsilon_val:.2f} (delta={args.delta})")
            except Exception as e_eps: 
                print(f"Error getting epsilon for shadow {shadow_idx}: {e_eps}")

        metric_key_for_print = "Micro_F1" if args.dataset == "celeba-xlarge" else "ACC"
        
        results_to_save = {
            metric_key_for_print: best_metric, 
            "num_train_samples": len(train_loader.dataset.indices) if hasattr(train_loader.dataset, 'indices') else len(train_loader.dataset),
        }
        if final_epsilon_val is not None:
            results_to_save["epsilon"] = final_epsilon_val
        
        output_json_file_path = os.path.join(output_shadow_dir, "results.json")
        with open(output_json_file_path, "w") as f_json:
            json.dump(results_to_save, f_json, indent=4)
        
        print(f"Shadow {shadow_idx} - Best {metric_key_for_print}: {best_metric:.4f}, saved to {output_json_file_path}")

        del train_loader, model, optimizer, criterion, privacy_engine, ema_model
        if args.method.startswith("dp") and 'optimized_train_loader' in locals() and isinstance(optimized_train_loader, BatchMemoryManager):
             pass
        torch.cuda.empty_cache()
    print(f"GPU {rank} finished processing its shadow models.")



def main():
    args = parse_args()
    set_seed(args.seed)
    
    num_gpus = torch.cuda.device_count()
    if num_gpus < 1:
        print("No GPUs available for training. Exiting.")
        return
    print(f"Found {num_gpus} GPUs.")
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_root_path = os.path.join(DATASETS_BASE_DIRS, DATASETS_SUBDIRS[args.dataset])
    
    clean_csv_path = os.path.join(dataset_root_path, "clean.csv")
    canary_csv_path = os.path.join(dataset_root_path, "canary.csv")

    if not os.path.exists(clean_csv_path):
        raise FileNotFoundError(f"clean.csv not found at {clean_csv_path}")
    if not os.path.exists(canary_csv_path):
        raise FileNotFoundError(f"canary.csv not found at {canary_csv_path}")

    clean_df_full = pd.read_csv(clean_csv_path)
    canary_df_full = pd.read_csv(canary_csv_path)
    
    if args.dataset == "celeba-xlarge":
        for attr in args.target_attributes:
            if attr not in clean_df_full.columns: raise ValueError(f"Clean DF missing CelebA attribute: {attr}")
            if attr not in canary_df_full.columns: raise ValueError(f"Canary DF missing CelebA attribute: {attr}")
        if 'target' not in clean_df_full.columns: raise ValueError("Clean DF for CelebA must have integer 'target' column for splitting.")
        if 'target' not in canary_df_full.columns: raise ValueError("Canary DF for CelebA must have integer 'target' column for splitting.")
    else: 
        if 'target' not in clean_df_full.columns: raise ValueError(f"Clean DF for {args.dataset} missing 'target' column.")
        if 'target' not in canary_df_full.columns: raise ValueError(f"Canary DF for {args.dataset} missing 'target' column.")


    stratify_col_clean = clean_df_full['target'] if clean_df_full['target'].nunique() > 1 else None
    clean_train_df, clean_test_df = train_test_split(
        clean_df_full, test_size=0.1, random_state=args.seed, stratify=stratify_col_clean
    )
    print(f"Dataset: {args.dataset}")
    print(f"  Clean Train Size: {len(clean_train_df)}, Clean Test Size: {len(clean_test_df)}")
    print(f"  Canary Size: {len(canary_df_full)}")

    shadow_in_indices_all, full_df_for_subsetting = prepare_lira_files(args, clean_train_df, canary_df_full)
    
    dataset_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(), # Included for the full dataset that subsets are drawn from
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), # Simple normalization
    ])
    test_eval_transform = transforms.Compose([ # No HFlip for test/eval
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    full_dataset_obj = MultiLabelDataset(
        df=full_df_for_subsetting,
        base_path=dataset_root_path, # Images are relative to this path
        transform=dataset_transform, # Transform with HFlip for training subsets
        is_celeba=(args.dataset == "celeba-xlarge"),
        target_attributes_list=args.target_attributes if args.dataset == "celeba-xlarge" else None
    )

    test_dataset_obj = MultiLabelDataset(
        df=clean_test_df.copy(), 
        base_path=dataset_root_path,
        transform=test_eval_transform, 
        is_celeba=(args.dataset == "celeba-xlarge"),
        target_attributes_list=args.target_attributes if args.dataset == "celeba-xlarge" else None
    )
    test_loader_main = DataLoader( 
        test_dataset_obj,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    all_shadow_indices_list = list(range(args.num_shadow))
    shadow_chunks_for_gpus = [[] for _ in range(num_gpus)]
    for i, shadow_idx_val in enumerate(all_shadow_indices_list):
        shadow_chunks_for_gpus[i % num_gpus].append(shadow_idx_val)
    
    print(f"Distributing {args.num_shadow} shadow models to {num_gpus} GPUs: {shadow_chunks_for_gpus}")

    processes = []
    for rank_idx, assigned_shadow_indices in enumerate(shadow_chunks_for_gpus):
        if not assigned_shadow_indices:
            print(f"GPU {rank_idx} has no shadows assigned, skipping process creation.")
            continue
        p = mp.Process(
            target=train_shadow_model,
            args=(
                rank_idx,
                args,
                assigned_shadow_indices,
                full_dataset_obj,           
                shadow_in_indices_all,      
                test_loader_main          
            ),
        )
        p.start()
        processes.append(p)

    for p_proc in processes:
        p_proc.join()

    print("All shadow model training processes have completed.")
    
    all_metrics_values = []
    all_epsilons_values = []
    
    primary_metric_key = "Micro_F1" if args.dataset == "celeba-xlarge" else "ACC"

    for s_idx in all_shadow_indices_list:
        result_file_path = os.path.join(args.output_dir, f"shadow_{s_idx}", "results.json")
        if os.path.exists(result_file_path):
            with open(result_file_path, "r") as f_res:
                result_data = json.load(f_res)
            if primary_metric_key in result_data:
                all_metrics_values.append(result_data[primary_metric_key])
            if "epsilon" in result_data:
                all_epsilons_values.append(result_data["epsilon"])
        else:
            print(f"Warning: Results file not found for shadow {s_idx}: {result_file_path}")

    if all_metrics_values:
        summary_output_dict = {
            f"Overall_Avg_{primary_metric_key}": np.mean(all_metrics_values) if all_metrics_values else 0.0,
            f"Overall_Std_{primary_metric_key}": np.std(all_metrics_values) if all_metrics_values else 0.0,
            "Num_Shadows_Reported": len(all_metrics_values),
            "Total_Shadows_Attempted": args.num_shadow
        }
        if all_epsilons_values: # Only add if DP was used and epsilons recorded
            summary_output_dict["Overall_Avg_Epsilon"] = np.mean(all_epsilons_values)
            summary_output_dict["Overall_Std_Epsilon"] = np.std(all_epsilons_values)
        
        summary_json_file_path = os.path.join(args.output_dir, "lira_training_summary.json") # Renamed for clarity
        with open(summary_json_file_path, "w") as f_summary:
            json.dump(summary_output_dict, f_summary, indent=4)
        
        print(f"\n--- LiRA Training Summary ({args.dataset}) ---")
        print(f"  Avg {primary_metric_key}: {summary_output_dict[f'Overall_Avg_{primary_metric_key}']:.4f} +/- {summary_output_dict[f'Overall_Std_{primary_metric_key}']:.4f}")
        if "Overall_Avg_Epsilon" in summary_output_dict:
            print(f"  Avg Epsilon: {summary_output_dict['Overall_Avg_Epsilon']:.2f} +/- {summary_output_dict['Overall_Std_Epsilon']:.2f}")
        print(f"  Results for {summary_output_dict['Num_Shadows_Reported']}/{summary_output_dict['Total_Shadows_Attempted']} shadow models.")
        print(f"  Summary saved to {summary_json_file_path}")
    else:
        print(f"No shadow model results found to aggregate. Attempted: {args.num_shadow} models.")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        current_method = mp.get_start_method(allow_none=True)
        if current_method != "spawn": print(f"Warning: MP start method was '{current_method}'. 'spawn' is recommended for CUDA.")
        else: print(f"MP start method already '{current_method}'.")
    
    main()