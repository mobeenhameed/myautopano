#!/usr/bin/env python
"""
Evaluate mean corner error across checkpoints for unsupervised homography model.

Loads every Nth checkpoint, computes mean corner error on test samples,
and produces a graph of error vs. epoch.
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import glob
import argparse
from tqdm import tqdm

sys.dont_write_bytecode = True

from Network.Network import UnsupervisedHomographyModel
from Misc.DataUtils import generate_homography_pair, stack_patch_pair


def load_model(checkpoint_path, device, patch_size=(128, 128)):
    """Load unsupervised model from checkpoint with training-matched config."""
    model = UnsupervisedHomographyModel(dropout=0.3).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def compute_mean_corner_error(model, test_images_dir, patch_size=(128, 128),
                               num_samples=500, rho=21, device='cuda'):
    """
    Compute mean corner error for a given model on test images.

    Returns:
        mean_error: float, average corner error in pixels
        std_error:  float, standard deviation of corner errors
        all_errors: np.array of per-sample errors
    """
    image_files = sorted(glob.glob(os.path.join(test_images_dir, '*.jpg')))
    if len(image_files) == 0:
        print(f"  No images found in {test_images_dir}")
        return None, None, None

    MP, NP = patch_size
    all_errors = []

    model.eval()
    with torch.no_grad():
        samples_collected = 0
        for img_path in image_files:
            if samples_collected >= num_samples:
                break

            IA = np.float32(cv2.imread(img_path))
            if IA is None:
                continue
            IA = IA / 255.0
            M, N = IA.shape[0], IA.shape[1]

            if M < MP + 2 * rho or N < NP + 2 * rho:
                continue

            try:
                PA, PB, H4Pt_gt = generate_homography_pair(
                    IA, patch_size=patch_size, rho=rho, max_translation=0
                )

                stacked = stack_patch_pair(PA, PB)
                stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
                PA_tensor = torch.from_numpy(PA).permute(2, 0, 1).unsqueeze(0).to(device)

                H4Pt_pred, warped_PA, H = model(stacked_tensor, PA_tensor)
                H4Pt_pred = H4Pt_pred.cpu().numpy()[0]

                pred_corners = H4Pt_pred.reshape(4, 2)
                gt_corners = H4Pt_gt.reshape(4, 2)
                corner_errors = np.linalg.norm(pred_corners - gt_corners, axis=1)
                mean_error = corner_errors.mean()

                all_errors.append(mean_error)
                samples_collected += 1

            except (ValueError, Exception):
                continue

    if len(all_errors) == 0:
        return None, None, None

    all_errors = np.array(all_errors)
    return all_errors.mean(), all_errors.std(), all_errors


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate mean corner error across training checkpoints'
    )
    parser.add_argument(
        '--CheckPointDir',
        default='../Checkpoints_Unsup/',
        help='Directory containing checkpoint files (default: ../Checkpoints_Unsup/)'
    )
    parser.add_argument(
        '--TestBasePath',
        default='../Data/Test/Phase2',
        help='Path to test images'
    )
    parser.add_argument(
        '--OutputPath',
        default='./Reports_Unsupervised',
        help='Directory to save output plot and text report'
    )
    parser.add_argument(
        '--PatchSize',
        type=int, nargs=2, default=[128, 128],
        help='Patch size used in training (default: 128 128)'
    )
    parser.add_argument(
        '--NumSamples',
        type=int, default=500,
        help='Number of test samples per checkpoint (default: 500)'
    )
    parser.add_argument(
        '--Step',
        type=int, default=5,
        help='Evaluate every Nth epoch checkpoint (default: 5)'
    )
    parser.add_argument(
        '--IncludeLast',
        action='store_true', default=True,
        help='Always include the last available checkpoint (default: True)'
    )

    args = parser.parse_args()
    patch_size = tuple(args.PatchSize)
    rho = min(patch_size[0], patch_size[1]) // 6  # match training

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ----------------------------------------------------------------
    # Discover epoch-end checkpoints: pattern {epoch}model.ckpt
    # ----------------------------------------------------------------
    ckpt_dir = args.CheckPointDir
    all_ckpts = glob.glob(os.path.join(ckpt_dir, '*model.ckpt'))
    epoch_to_path = {}
    for p in all_ckpts:
        base = os.path.basename(p)
        # Epoch-end checkpoints are named like "5model.ckpt"
        # Mid-epoch checkpoints are named like "5a0model.ckpt"
        name = base.replace('model.ckpt', '')
        if 'a' in name:
            continue  # skip mid-epoch checkpoints
        try:
            epoch = int(name)
            epoch_to_path[epoch] = p
        except ValueError:
            continue

    if not epoch_to_path:
        print(f"ERROR: No epoch-end checkpoints found in {ckpt_dir}")
        return

    max_epoch = max(epoch_to_path.keys())
    min_epoch = min(epoch_to_path.keys())

    # Build list of epochs to evaluate
    eval_epochs = list(range(min_epoch, max_epoch + 1, args.Step))
    if args.IncludeLast and max_epoch not in eval_epochs:
        eval_epochs.append(max_epoch)
    # Only keep epochs that have checkpoints
    eval_epochs = sorted([e for e in eval_epochs if e in epoch_to_path])

    print("=" * 70)
    print("CHECKPOINT CORNER ERROR EVALUATION")
    print("=" * 70)
    print(f"Checkpoint dir : {ckpt_dir}")
    print(f"Test images    : {args.TestBasePath}")
    print(f"Patch size     : {patch_size}")
    print(f"Rho            : {rho}px (matching training)")
    print(f"Samples/ckpt   : {args.NumSamples}")
    print(f"Device         : {device}")
    print(f"Epochs to eval : {eval_epochs}")
    print("=" * 70 + "\n")

    # ----------------------------------------------------------------
    # Evaluate each checkpoint
    # ----------------------------------------------------------------
    results = {}  # epoch -> (mean, std)

    for epoch in tqdm(eval_epochs, desc="Evaluating checkpoints"):
        ckpt_path = epoch_to_path[epoch]
        tqdm.write(f"\n--- Epoch {epoch} ({os.path.basename(ckpt_path)}) ---")

        model = load_model(ckpt_path, device, patch_size=patch_size)
        mean_err, std_err, _ = compute_mean_corner_error(
            model, args.TestBasePath,
            patch_size=patch_size,
            num_samples=args.NumSamples,
            rho=rho,
            device=device
        )

        if mean_err is not None:
            results[epoch] = (mean_err, std_err)
            tqdm.write(f"  Mean corner error: {mean_err:.4f} +/- {std_err:.4f} px")
        else:
            tqdm.write(f"  FAILED - no valid samples")

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    if not results:
        print("\nERROR: No results collected.")
        return

    # ----------------------------------------------------------------
    # Save text report
    # ----------------------------------------------------------------
    os.makedirs(args.OutputPath, exist_ok=True)
    report_path = os.path.join(args.OutputPath, 'checkpoint_errors.txt')

    epochs_sorted = sorted(results.keys())
    means = [results[e][0] for e in epochs_sorted]
    stds = [results[e][1] for e in epochs_sorted]

    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Mean Corner Error per Checkpoint\n")
        f.write(f"Rho: {rho}px | Samples/ckpt: {args.NumSamples}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'Epoch':>6}  {'Mean Error (px)':>16}  {'Std Dev (px)':>14}\n")
        f.write("-" * 42 + "\n")
        for e, m, s in zip(epochs_sorted, means, stds):
            f.write(f"{e:>6}  {m:>16.4f}  {s:>14.4f}\n")
        f.write("-" * 42 + "\n")
        best_epoch = epochs_sorted[int(np.argmin(means))]
        best_mean = min(means)
        f.write(f"\nBest checkpoint: Epoch {best_epoch} "
                f"(Mean error: {best_mean:.4f}px)\n")
        f.write("=" * 60 + "\n")

    print(f"\n✓ Text report saved to: {report_path}")

    # ----------------------------------------------------------------
    # Plot: Mean Corner Error vs Epoch
    # ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(epochs_sorted, means, yerr=stds,
                fmt='o-', color='steelblue', ecolor='lightcoral',
                elinewidth=1.5, capsize=4, linewidth=2, markersize=7,
                label='Mean Corner Error')

    # Highlight the best checkpoint
    ax.axhline(best_mean, color='green', linestyle='--', linewidth=1,
               alpha=0.7, label=f'Best: Epoch {best_epoch} ({best_mean:.2f}px)')
    ax.plot(best_epoch, best_mean, '*', color='green', markersize=15, zorder=5)

    # Annotate each point
    for e, m in zip(epochs_sorted, means):
        ax.annotate(f'{m:.1f}', (e, m), textcoords='offset points',
                    xytext=(0, 12), ha='center', fontsize=8, color='dimgray')

    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Mean Corner Error (pixels)', fontsize=13)
    ax.set_title('Unsupervised Model: Corner Error vs Training Epoch',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(epochs_sorted)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(args.OutputPath, 'checkpoint_corner_error.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Plot saved to: {plot_path}")
    print(f"\nBest checkpoint: Epoch {best_epoch} "
          f"(Mean corner error: {best_mean:.4f}px)\n")


if __name__ == '__main__':
    main()
