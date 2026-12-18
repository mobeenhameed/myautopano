#!/usr/bin/env python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""


# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)
# termcolor, do (pip install termcolor)

import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from Network.Network import HomographyModel, LossFn
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from Misc.MiscUtils import *
from Misc.DataUtils import (
    SetupAll,
    ReadDirNames,
    generate_homography_pair,
    stack_patch_pair,
    load_static_val_dataset,
)
from torchvision.transforms import ToTensor
import argparse
import shutil
import string
from termcolor import colored, cprint
import math as m
from tqdm import tqdm


def GenerateBatch(BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize):
    """
    Generate a mini-batch of synthetic homography pairs for HomographyNet.

    For each sample: load a random MSCOCO image, generate (PA, PB) with known H4Pt
    using random patch + random corner perturbation + warp. Stack PA and PB
    depth-wise to form input; label is H4Pt = CB - CA (8 values).

    Inputs:
    BasePath - Path to COCO folder without "/" at the end
    DirNamesTrain - List of relative paths to train images (no extension)
    TrainCoordinates - Unused (labels H4Pt are generated on-the-fly)
    ImageSize - [MP, NP, C] patch dimensions and channels
    MiniBatchSize - Number of pairs per batch

    Outputs:
    I1Batch - Batch of stacked patches (B, MP, NP, 2*C), e.g. (B, 32, 32, 6)
    CoordinatesBatch - Batch of H4Pt labels (B, 8)
    """
    I1Batch = []
    CoordinatesBatch = []

    MP, NP = ImageSize[0], ImageSize[1]
    patch_size = (MP, NP)
    # Max corner perturbation in pixels; keep patch + 2*rho inside image
    # REDUCED from //4 to //6 for easier learning (was 32px, now ~21px)
    # Larger perturbations make training more difficult - start smaller
    rho = min(MP, NP) // 6
    if rho < 1:
        rho = 1

    ImageNum = 0
    while ImageNum < MiniBatchSize:
        RandIdx = random.randint(0, len(DirNamesTrain) - 1)
        RandImageName = BasePath + os.sep + DirNamesTrain[RandIdx] + ".jpg"
        IA = np.float32(cv2.imread(RandImageName))
        if IA is None:
            continue
        # Normalize image to [0, 1] range - critical for neural network training
        IA = IA / 255.0
        M, N = IA.shape[0], IA.shape[1]
        if M < MP + 2 * rho or N < NP + 2 * rho:
            continue
        try:
            PA, PB, H4Pt = generate_homography_pair(
                IA, patch_size=patch_size, rho=rho, max_translation=0
            )
        except ValueError:
            continue
        stacked = stack_patch_pair(PA, PB)
        I1Batch.append(torch.from_numpy(stacked))
        CoordinatesBatch.append(torch.tensor(H4Pt, dtype=torch.float32))
        ImageNum += 1

    return torch.stack(I1Batch), torch.stack(CoordinatesBatch)


def GenerateBatchUnsupervised(BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize):
    """
    Generate a mini-batch for unsupervised homography training.
    
    Returns additional data needed for unsupervised approach:
    - Separate PA patches (for warping)
    - Corner coordinates CA (for TensorDLT)
    - PB patches (for photometric loss)
    
    Inputs:
    BasePath - Path to COCO folder without "/" at the end
    DirNamesTrain - List of relative paths to train images (no extension)
    TrainCoordinates - Unused (labels H4Pt are generated on-the-fly)
    ImageSize - [MP, NP, C] patch dimensions and channels
    MiniBatchSize - Number of pairs per batch
    
    Outputs:
    StackedBatch - Batch of stacked patches (B, MP, NP, 2*C)
    PABatch - Batch of PA patches (B, C, MP, NP)
    PBBatch - Batch of PB patches (B, C, MP, NP)
    CABatch - Batch of CA corners (B, 4, 2)
    H4PtBatch - Batch of H4Pt labels (B, 8) - for evaluation only
    """
    StackedList = []
    PAList = []
    PBList = []
    CAList = []
    H4PtList = []
    
    MP, NP = ImageSize[0], ImageSize[1]
    patch_size = (MP, NP)
    # Max corner perturbation in pixels
    # REDUCED from //4 to //6 for easier learning (was 32px, now ~21px)
    # Larger perturbations make training more difficult - start smaller
    rho = min(MP, NP) // 6
    if rho < 1:
        rho = 1
    
    ImageNum = 0
    while ImageNum < MiniBatchSize:
        RandIdx = random.randint(0, len(DirNamesTrain) - 1)
        RandImageName = BasePath + os.sep + DirNamesTrain[RandIdx] + ".jpg"
        IA = np.float32(cv2.imread(RandImageName))
        if IA is None:
            continue
        # Normalize image to [0, 1] range
        IA = IA / 255.0
        M, N = IA.shape[0], IA.shape[1]
        if M < MP + 2 * rho or N < NP + 2 * rho:
            continue
        
        try:
            # Generate homography pair with debug info to get corners
            PA, PB, H4Pt, debug_info = generate_homography_pair(
                IA, patch_size=patch_size, rho=rho, max_translation=0, return_debug=True
            )
        except ValueError:
            continue
        
        # Get corner coordinates CA from debug info
        CA = debug_info['CA']  # (4, 2)
        
        # Stack patches for network input
        stacked = stack_patch_pair(PA, PB)
        
        # Convert to tensors
        # Stacked: (H, W, 2*C)
        # PA, PB: (H, W, C) -> need to convert to (C, H, W) for PyTorch
        StackedList.append(torch.from_numpy(stacked))
        PAList.append(torch.from_numpy(PA).permute(2, 0, 1))  # (C, H, W)
        PBList.append(torch.from_numpy(PB).permute(2, 0, 1))  # (C, H, W)
        CAList.append(torch.from_numpy(CA))  # (4, 2)
        H4PtList.append(torch.tensor(H4Pt, dtype=torch.float32))  # (8,)
        
        ImageNum += 1
    
    return (
        torch.stack(StackedList),  # (B, H, W, 2*C)
        torch.stack(PAList),        # (B, C, H, W)
        torch.stack(PBList),        # (B, C, H, W)
        torch.stack(CAList),        # (B, 4, 2)
        torch.stack(H4PtList)       # (B, 8)
    )


def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, NumValSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print("Number of Epochs Training will run for " + str(NumEpochs))
    print("Factor of reduction in training data is " + str(DivTrain))
    print("Mini Batch Size " + str(MiniBatchSize))
    print("Number of Training Images " + str(NumTrainSamples))
    print("Number of Validation Images " + str(NumValSamples))
    if LatestFile is not None:
        print("Loading latest checkpoint with the name " + LatestFile)

def ComputeMeanCornerError(model, TestBasePath, ImageSize, device, num_samples=1000):
    """
    Compute mean corner error on the test set for the unsupervised model.
    
    Generates synthetic homography pairs from test images and compares
    the predicted H4Pt to the ground-truth H4Pt (4-point corner RMSE).
    
    Inputs:
    model - Unsupervised homography model
    TestBasePath - Path to test images directory (images at TestBasePath/*.jpg)
    ImageSize - [MP, NP, C]
    device - torch device
    num_samples - Number of test samples to evaluate (default: 1000)
    
    Outputs:
    mean_error - Mean corner error in pixels
    std_error - Standard deviation of corner errors
    """
    MP, NP = ImageSize[0], ImageSize[1]
    patch_size = (MP, NP)
    # IMPORTANT: match the perturbation magnitude used during training data generation.
    # GenerateBatchUnsupervised() uses rho = min(MP, NP) // 6 (~21px for 128x128).
    # If we evaluate with a larger rho (//4 = 32px), mean corner error can look worse
    # (or even trend upward) even while photometric loss improves.
    rho = min(MP, NP) // 6
    if rho < 1:
        rho = 1
    
    image_files = sorted(glob.glob(os.path.join(TestBasePath, '*.jpg')))
    if len(image_files) == 0:
        print(f"  [WARN] No images found in {TestBasePath}")
        return None, None
    
    model.eval()
    all_errors = []
    
    with torch.no_grad():
        samples_collected = 0
        idx = 0
        while samples_collected < num_samples and idx < len(image_files):
            RandImageName = image_files[idx]
            idx += 1
            
            IA = cv2.imread(RandImageName)
            if IA is None:
                print(f"  [WARN] Could not read image: {RandImageName}")
                continue
            IA = np.float32(IA) / 255.0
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
                H4Pt_pred_np = H4Pt_pred.cpu().numpy()[0]
                
                # Mean corner error: average L2 distance across the 4 corner displacements
                pred_corners = H4Pt_pred_np.reshape(4, 2)
                gt_corners = H4Pt_gt.reshape(4, 2)
                corner_errors = np.linalg.norm(pred_corners - gt_corners, axis=1)
                mean_error = corner_errors.mean()
                
                all_errors.append(mean_error)
                samples_collected += 1
                
            except (ValueError, Exception):
                continue
    
    model.train()
    
    if len(all_errors) == 0:
        return None, None
    
    all_errors = np.array(all_errors)
    return all_errors.mean(), all_errors.std()


def ComputeValidationLoss(model, MiniBatchSize, device, is_unsupervised=False,
                          val_patches=None, val_labels=None, 
                          BasePath=None, DirNamesVal=None, ImageSize=None):
    """
    Compute validation loss on validation data for both supervised and unsupervised models.
    
    If val_patches and val_labels are provided, uses static validation dataset.
    Otherwise, falls back to on-the-fly generation (legacy behavior).
    
    Inputs:
    model - The trained model
    MiniBatchSize - Size of mini-batch
    device - torch device (CPU/GPU)
    is_unsupervised - Whether using unsupervised model
    val_patches - (Optional) Pre-loaded validation patches array
    val_labels - (Optional) Pre-loaded validation labels array
    BasePath - (Legacy) Path to data folder for on-the-fly generation
    DirNamesVal - (Legacy) List of validation image names
    ImageSize - (Legacy) Size of patches
    
    Outputs:
    avg_val_loss - Average validation loss
    """
    from Network.Network import PhotometricLoss
    
    model.eval()  # Set model to evaluation mode
    val_losses = []
    
    with torch.no_grad():  # Disable gradient computation for validation
        if is_unsupervised:
            # For unsupervised: need to generate batches with corners and separate patches
            NumValBatches = max(1, len(DirNamesVal) // MiniBatchSize // 10)
            for _ in range(NumValBatches):
                StackedBatch, PABatch, PBBatch, CABatch, H4PtBatch = GenerateBatchUnsupervised(
                    BasePath, DirNamesVal, None, ImageSize, MiniBatchSize
                )
                StackedBatch = StackedBatch.to(device)
                PABatch = PABatch.to(device)
                PBBatch = PBBatch.to(device)
                
                H4Pt_pred, warped_PA, H, mask = model(StackedBatch, PABatch, return_mask=True)
                LossThisBatch = PhotometricLoss(warped_PA, PBBatch, mask=mask)
                val_losses.append(LossThisBatch.item())
        else:
            # Use static validation dataset if available (supervised only)
            if val_patches is not None and val_labels is not None:
                num_val_samples = len(val_patches)
                num_batches = max(1, num_val_samples // MiniBatchSize)
                
                for batch_idx in range(num_batches):
                    start_idx = batch_idx * MiniBatchSize
                    end_idx = min(start_idx + MiniBatchSize, num_val_samples)
                    
                    batch_patches = val_patches[start_idx:end_idx]
                    batch_labels = val_labels[start_idx:end_idx]
                    
                    I1Batch = torch.from_numpy(batch_patches).to(device)
                    CoordinatesBatch = torch.from_numpy(batch_labels).to(device)
                    
                    PredictedCoordinatesBatch = model(I1Batch)
                    LossThisBatch = LossFn(PredictedCoordinatesBatch, CoordinatesBatch)
                    val_losses.append(LossThisBatch.item())
            else:
                # Legacy: on-the-fly generation (not recommended)
                print("  Warning: Using on-the-fly validation (consider generating static dataset)")
                NumValBatches = max(1, len(DirNamesVal) // MiniBatchSize // 10)
                for _ in range(NumValBatches):
                    I1Batch, CoordinatesBatch = GenerateBatch(
                        BasePath, DirNamesVal, None, ImageSize, MiniBatchSize
                    )
                    I1Batch = I1Batch.to(device)
                    CoordinatesBatch = CoordinatesBatch.to(device)
                    
                    PredictedCoordinatesBatch = model(I1Batch)
                    LossThisBatch = LossFn(PredictedCoordinatesBatch, CoordinatesBatch)
                    val_losses.append(LossThisBatch.item())
    
    model.train()  # Set model back to training mode
    return np.mean(val_losses)


def TrainOperation(
    DirNamesTrain,
    DirNamesVal,
    TrainCoordinates,
    NumTrainSamples,
    NumValSamples,
    ImageSize,
    NumEpochs,
    MiniBatchSize,
    SaveCheckPoint,
    CheckPointPath,
    DivTrain,
    LatestFile,
    BasePath,
    LogsPath,
    ModelType,
    ValDatasetPath=None,
    TestBasePath=None,
):
    """
    Inputs:
    ImgPH is the Input Image placeholder
    DirNamesTrain - Variable with Subfolder paths to train files
    DirNamesVal - Variable with Subfolder paths to validation files
    TrainCoordinates - Coordinates corresponding to Train/Test
    NumTrainSamples - length(Train)
    NumValSamples - length(Val)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
    LatestFile - Latest checkpointfile to continue training
    BasePath - Path to COCO folder without "/" at the end
    LogsPath - Path to save Tensorboard Logs
        ModelType - Supervised or Unsupervised Model
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    """
    # Setup device (GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Load static validation dataset if path is provided
    val_patches, val_labels = None, None
    if ValDatasetPath is not None and os.path.exists(ValDatasetPath):
        try:
            val_patches, val_labels = load_static_val_dataset(ValDatasetPath)
            print(f"Using STATIC validation dataset from: {ValDatasetPath}")
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            print("Falling back to on-the-fly validation generation")
    else:
        print("No static validation dataset provided - using on-the-fly generation")
        print("  (Run GenerateValDataset.py to create a static validation set)")
    
    # Select model based on ModelType
    print(f"\n{'='*70}")
    print(f"Model Type: {ModelType}")
    print(f"{'='*70}")
    
    if ModelType == "Unsup":
        from Network.Network import UnsupervisedHomographyModel, PhotometricLoss
        model = UnsupervisedHomographyModel(dropout=0.3).to(device)
        is_unsupervised = True
        # Small learning rate per paper (Section V): 0.0001 for unsupervised
        learning_rate = 0.0001
        print("Using UNSUPERVISED model with photometric loss")
    else:
        model = HomographyModel().to(device)
        is_unsupervised = False
        learning_rate = 0.0005  # Standard LR for supervised
        print("Using SUPERVISED model with MSE loss")
    
    print(f"Learning Rate: {learning_rate}")
    print(f"{'='*70}\n")

    ###############################################
    # Fill your optimizer of choice here!
    ###############################################
    Optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Learning rate scheduler - gradually reduces LR for better convergence
    Scheduler = CosineAnnealingLR(Optimizer, T_max=NumEpochs, eta_min=1e-6)
    
    # Warmup settings for unsupervised training (helps with initial instability)
    warmup_epochs = 3 if is_unsupervised else 0
    warmup_factor = 0.1 if is_unsupervised else 1.0

    # Tensorboard
    # Create a summary to monitor loss tensor
    Writer = SummaryWriter(LogsPath)

    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile + ".ckpt", map_location=device)
        # Extract only numbers from the name
        StartEpoch = int("".join(c for c in LatestFile.split("a")[0] if c.isdigit()))
        model.load_state_dict(CheckPoint["model_state_dict"])
        print("Loaded latest checkpoint with the name " + LatestFile + "....")
    else:
        StartEpoch = 0
        print("New model initialized....")

    # Training loop with detailed loss logging
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70)
    
    for Epochs in tqdm(range(StartEpoch, NumEpochs), desc="Epochs", position=0):
        # Be explicit: training mode for BN/Dropout before each epoch.
        model.train()
        NumIterationsPerEpoch = int(NumTrainSamples / MiniBatchSize / DivTrain)
        epoch_losses = []
        
        # Apply warmup learning rate for initial epochs (unsupervised only)
        if Epochs < warmup_epochs:
            warmup_lr = learning_rate * (warmup_factor + (1.0 - warmup_factor) * (Epochs + 1) / warmup_epochs)
            for param_group in Optimizer.param_groups:
                param_group['lr'] = warmup_lr
            print(f"\n{'='*70}")
            print(f"Epoch [{Epochs + 1}/{NumEpochs}] (WARMUP)")
            print(f"  Warmup LR: {warmup_lr:.6f} -> {learning_rate:.6f}")
            print(f"{'='*70}")
        else:
            print(f"\n{'='*70}")
            print(f"Epoch [{Epochs + 1}/{NumEpochs}]")
            print(f"{'='*70}")
        
        for PerEpochCounter in tqdm(range(NumIterationsPerEpoch), desc=f"Epoch {Epochs+1}", leave=False, position=1):
            if is_unsupervised:
                # Unsupervised training: generate batch with corners and separate patches
                StackedBatch, PABatch, PBBatch, CABatch, H4PtBatch = GenerateBatchUnsupervised(
                    BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize
                )
                
                # Move data to GPU
                StackedBatch = StackedBatch.to(device)
                PABatch = PABatch.to(device)
                PBBatch = PBBatch.to(device)
                
                # Forward pass through unsupervised model (use valid-pixel mask for loss)
                # Note: CA is NOT passed — model uses local patch coords internally
                H4Pt_pred, warped_PA, H, mask = model(StackedBatch, PABatch, return_mask=True)
                
                # Compute masked photometric loss (ignore out-of-bounds/zero-filled regions)
                LossThisBatch = PhotometricLoss(warped_PA, PBBatch, mask=mask)
            else:
                # Supervised training: standard batch generation
                I1Batch, CoordinatesBatch = GenerateBatch(
                    BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize
                )

                # Move data to GPU
                I1Batch = I1Batch.to(device)
                CoordinatesBatch = CoordinatesBatch.to(device)

                # Predict output with forward pass
                PredictedCoordinatesBatch = model(I1Batch)
                LossThisBatch = LossFn(PredictedCoordinatesBatch, CoordinatesBatch)

            Optimizer.zero_grad()
            LossThisBatch.backward()
            
            # Gradient clipping to prevent exploding gradients (especially for unsupervised)
            if is_unsupervised:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            Optimizer.step()
            
            # Track loss
            loss_value = LossThisBatch.item()
            epoch_losses.append(loss_value)

            # Print loss every 10 iterations
            if PerEpochCounter % 10 == 0:
                avg_loss_last_10 = np.mean(epoch_losses[-10:]) if len(epoch_losses) >= 10 else np.mean(epoch_losses)
                print(f"  Iter [{PerEpochCounter}/{NumIterationsPerEpoch}] | Loss: {loss_value:.6f} | Avg(last 10): {avg_loss_last_10:.6f}")

            # Save checkpoint every some SaveCheckPoint's iterations
            if PerEpochCounter % SaveCheckPoint == 0:
                # Save the Model learnt in this epoch
                SaveName = (
                    CheckPointPath
                    + str(Epochs)
                    + "a"
                    + str(PerEpochCounter)
                    + "model.ckpt"
                )

                torch.save(
                    {
                        "epoch": Epochs,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": Optimizer.state_dict(),
                        "loss": LossThisBatch,
                    },
                    SaveName,
                )
                print(f"  ✓ Checkpoint saved: {SaveName}")

            # Tensorboard
            Writer.add_scalar(
                "LossEveryIter",
                LossThisBatch.item(),
                Epochs * NumIterationsPerEpoch + PerEpochCounter,
            )
            # If you don't flush the tensorboard doesn't update until a lot of iterations!
            Writer.flush()

        # Epoch summary
        epoch_avg_loss = np.mean(epoch_losses)
        epoch_min_loss = np.min(epoch_losses)
        epoch_max_loss = np.max(epoch_losses)
        
        # Compute validation loss
        print(f"\nComputing validation loss...")
        val_loss = ComputeValidationLoss(
            model, MiniBatchSize, device, is_unsupervised=is_unsupervised,
            val_patches=val_patches, val_labels=val_labels,
            BasePath=BasePath, DirNamesVal=DirNamesVal, ImageSize=ImageSize
        )
        
        # Compute mean corner error on test set (unsupervised only)
        mean_corner_error = None
        if is_unsupervised and TestBasePath is not None:
            print(f"Computing mean corner error on test set...")
            mean_corner_error, std_corner_error = ComputeMeanCornerError(
                model, TestBasePath, ImageSize, device
            )
        
        print(f"\n{'='*70}")
        print(f"Epoch [{Epochs + 1}/{NumEpochs}] Summary:")
        print(f"  Training Loss (avg): {epoch_avg_loss:.6f}")
        print(f"  Training Loss (min): {epoch_min_loss:.6f}")
        print(f"  Training Loss (max): {epoch_max_loss:.6f}")
        print(f"  Validation Loss: {val_loss:.6f}")
        if mean_corner_error is not None:
            print(f"  Mean Corner Error (test): {mean_corner_error:.4f} ± {std_corner_error:.4f} px")
        print(f"{'='*70}")
        
        # Log epoch metrics to tensorboard
        Writer.add_scalar("LossPerEpoch/Train", epoch_avg_loss, Epochs)
        Writer.add_scalar("LossPerEpoch/Validation", val_loss, Epochs)
        if mean_corner_error is not None:
            Writer.add_scalar("MeanCornerError/Test", mean_corner_error, Epochs)
        Writer.flush()
        
        # Step the learning rate scheduler (after warmup period)
        if Epochs >= warmup_epochs:
            Scheduler.step()
        current_lr = Optimizer.param_groups[0]['lr']
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Save model every epoch
        SaveName = CheckPointPath + str(Epochs) + "model.ckpt"
        torch.save(
            {
                "epoch": Epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": Optimizer.state_dict(),
                "loss": LossThisBatch,
            },
            SaveName,
        )
        print(f"✓ Model saved: {SaveName}\n")
    
    # Training complete
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"Total epochs trained: {NumEpochs}")
    print(f"Final checkpoint: {SaveName}")
    print("="*70 + "\n")


def main():
    """
    Inputs:
    # None
    # Outputs:
    # Runs the Training and testing code based on the Flag
    #"""
    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--BasePath",
        default="Phase2/Data",
        help="Base path of images, Default:Phase2/Data",
    )
    Parser.add_argument(
        "--CheckPointPath",
        default=None,
        help="Path to save Checkpoints, Default: ../Checkpoints/ (Sup) or ../Checkpoints_Unsup/ (Unsup)",
    )

    Parser.add_argument(
        "--ModelType",
        default="Unsup",
        help="Model type, Supervised or Unsupervised? Choose from Sup and Unsup, Default:Unsup",
    )
    Parser.add_argument(
        "--NumEpochs",
        type=int,
        default=50,
        help="Number of Epochs to Train for, Default:50",
    )
    Parser.add_argument(
        "--DivTrain",
        type=int,
        default=1,
        help="Factor to reduce Train data by per epoch, Default:1",
    )
    Parser.add_argument(
        "--MiniBatchSize",
        type=int,
        default=1,
        help="Size of the MiniBatch to use, Default:1",
    )
    Parser.add_argument(
        "--LoadCheckPoint",
        type=int,
        default=0,
        help="Load Model from latest Checkpoint from CheckPointsPath?, Default:0",
    )
    Parser.add_argument(
        "--LogsPath",
        default=None,
        help="Path to save Logs for Tensorboard, Default: Logs/ (Sup) or Logs_Unsup/ (Unsup)",
    )
    Parser.add_argument(
        "--ValDatasetPath",
        default="./ValDataset",
        help="Path to static validation dataset (run GenerateValDataset.py to create), Default=./ValDataset",
    )

    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    BasePath = Args.BasePath
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    ModelType = Args.ModelType
    ValDatasetPath = Args.ValDatasetPath
    
    # Set checkpoint path based on model type if not specified
    if Args.CheckPointPath is None:
        if ModelType == "Unsup":
            CheckPointPath = "../Checkpoints_Unsup/"
        else:
            CheckPointPath = "../Checkpoints/"
    else:
        CheckPointPath = Args.CheckPointPath
    
    # Set logs path based on model type if not specified
    if Args.LogsPath is None:
        if ModelType == "Unsup":
            LogsPath = "Logs_Unsup/"
        else:
            LogsPath = "Logs/"
    else:
        LogsPath = Args.LogsPath
    
    # Create directories if they don't exist
    os.makedirs(CheckPointPath, exist_ok=True)
    os.makedirs(LogsPath, exist_ok=True)
    print(f"\nCheckpoint path: {CheckPointPath}")
    print(f"Logs path: {LogsPath}")

    # Setup all needed parameters including file reading
    (
        DirNamesTrain,
        DirNamesVal,
        SaveCheckPoint,
        ImageSize,
        NumTrainSamples,
        NumValSamples,
        TrainCoordinates,
        NumClasses,
    ) = SetupAll(BasePath, CheckPointPath)

    # Test images path for corner error evaluation (matching GenerateReportsUnsupervised.py)
    TestBasePath = os.path.join(BasePath, "Test", "Phase2")
    test_images = glob.glob(os.path.join(TestBasePath, '*.jpg'))
    print(f"Number of Test Images: {len(test_images)} (from {TestBasePath})")

    # Find Latest Checkpoint File
    if LoadCheckPoint == 1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None

    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, NumValSamples, LatestFile)

    TrainOperation(
        DirNamesTrain,
        DirNamesVal,
        TrainCoordinates,
        NumTrainSamples,
        NumValSamples,
        ImageSize,
        NumEpochs,
        MiniBatchSize,
        SaveCheckPoint,
        CheckPointPath,
        DivTrain,
        LatestFile,
        BasePath,
        LogsPath,
        ModelType,
        ValDatasetPath,
        TestBasePath,
    )


if __name__ == "__main__":
    main()
