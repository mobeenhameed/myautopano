"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

import pytorch_lightning as pl
import torch.nn as nn
import sys
import torch
import numpy as np
import torch.nn.functional as F
import kornia  # You can use this to get the transform and warp in this project

# Don't generate pyc codes
sys.dont_write_bytecode = True


def LossFn(pred, base):
    ###############################################
    # Fill your loss function of choice here!
    ###############################################

    ###############################################
    # You can use kornia to get the transform and warp in this project
    # Bonus if you implement it yourself
    ###############################################
    loss = torch.nn.MSELoss()
    return loss(pred, base)


def PhotometricLoss(warped_PA, PB, mask=None, eps=1e-8):
    """
    Photometric loss function for unsupervised learning (Eqn. 4 from paper).
    Computes average L1 pixel-wise error between warped patch PA and patch PB.
    
    No masking — the paper averages over all pixels including zero-filled borders.
    
    Args:
        warped_PA: Warped patch A (B, C, H, W)
        PB: Target patch B (B, C, H, W)
        mask: Optional validity mask (B, 1, H, W). 1=valid pixel, 0=invalid/out-of-bounds.
    
    Returns:
        L1 loss value
    """
    diff = torch.abs(warped_PA - PB)
    if mask is None:
        return torch.mean(diff)

    # Broadcast mask over channels and compute mean over *valid* pixels only.
    # Normalize by (#valid_pixels * C) so the loss can't be minimized by shrinking
    # the valid region (out-of-bounds warps).
    diff = diff * mask
    denom = (mask.sum() * warped_PA.shape[1]) + eps
    return diff.sum() / denom


def TensorDLT(CA, CB, device='cuda'):
    """
    Tensor Direct Linear Transform (DLT) to compute 3x3 homography from point correspondences.
    Implements Section IV.B from "Unsupervised Deep Homography" paper.
    
    Uses the assumption that H[2,2] = 1 to solve for 8 parameters using pseudo-inverse.
    
    Args:
        CA: Source corners (B, 4, 2) - corners of patch A
        CB: Target corners (B, 4, 2) - predicted corners (CA + H4Pt)
        device: torch device
    
    Returns:
        H: Homography matrix (B, 3, 3)
    """
    batch_size = CA.shape[0]
    
    # Initialize A matrix (B, 8, 8) and b vector (B, 8)
    A = torch.zeros(batch_size, 8, 8, dtype=torch.float32, device=device)
    b = torch.zeros(batch_size, 8, dtype=torch.float32, device=device)
    
    # Build the system of equations for each point correspondence
    # For each of 4 corners, we get 2 equations
    # Standard DLT formulation to map (u,v) -> (u',v'):
    # Equation for u': -u*h11 - v*h12 - h13 + u'*u*h31 + u'*v*h32 = -u'
    # Equation for v': -u*h21 - v*h22 - h23 + v'*u*h31 + v'*v*h32 = -v'
    for i in range(4):
        # Get source and target coordinates
        u, v = CA[:, i, 0], CA[:, i, 1]  # (B,)
        u_prime, v_prime = CB[:, i, 0], CB[:, i, 1]  # (B,)
        
        # First equation (for u'): [-u, -v, -1, 0, 0, 0, u'*u, u'*v] @ [h11..h32] = -u'
        row_idx = 2 * i
        A[:, row_idx, 0] = -u
        A[:, row_idx, 1] = -v
        A[:, row_idx, 2] = -1
        A[:, row_idx, 6] = u_prime * u
        A[:, row_idx, 7] = u_prime * v
        b[:, row_idx] = -u_prime
        
        # Second equation (for v'): [0, 0, 0, -u, -v, -1, v'*u, v'*v] @ [h11..h32] = -v'
        row_idx = 2 * i + 1
        A[:, row_idx, 3] = -u
        A[:, row_idx, 4] = -v
        A[:, row_idx, 5] = -1
        A[:, row_idx, 6] = v_prime * u
        A[:, row_idx, 7] = v_prime * v
        b[:, row_idx] = -v_prime
    
    # Solve using pseudo-inverse: h = pinv(A) @ b
    # h contains [h11, h12, h13, h21, h22, h23, h31, h32] (8 values, H33=1)
    try:
        h = torch.linalg.lstsq(A, b.unsqueeze(-1)).solution.squeeze(-1)  # (B, 8)
    except:
        # Fallback to manual pseudo-inverse if lstsq fails
        A_pinv = torch.pinverse(A)  # (B, 8, 8)
        h = torch.bmm(A_pinv, b.unsqueeze(-1)).squeeze(-1)  # (B, 8)
    
    # Construct 3x3 homography matrix with H[2,2] = 1
    H = torch.zeros(batch_size, 3, 3, dtype=torch.float32, device=device)
    H[:, 0, 0] = h[:, 0]  # h11
    H[:, 0, 1] = h[:, 1]  # h12
    H[:, 0, 2] = h[:, 2]  # h13
    H[:, 1, 0] = h[:, 3]  # h21
    H[:, 1, 1] = h[:, 4]  # h22
    H[:, 1, 2] = h[:, 5]  # h23
    H[:, 2, 0] = h[:, 6]  # h31
    H[:, 2, 1] = h[:, 7]  # h32
    H[:, 2, 2] = 1.0      # h33 (assumed to be 1)
    
    return H


def SpatialTransformer(PA, H, patch_size=(128, 128), return_mask=False):
    """
    Spatial Transformer Network to warp patch PA using homography H.
    Implements Section IV.C from "Unsupervised Deep Homography" paper.
    
    Uses kornia for differentiable perspective warping with bilinear interpolation.
    Out-of-bounds pixels are zero-filled (consistent with the paper's bilinear sampling).
    
    Args:
        PA: Source patch (B, C, H, W) - patch A to be warped
        H: Homography matrix (B, 3, 3)
        patch_size: Output size (height, width)
    
    Returns:
        warped_PA: Warped patch (B, C, H, W)
        mask: (Optional) Validity mask (B, 1, H, W) where 1=in-bounds after warping.
    """
    # Use kornia's warp_perspective for differentiable warping
    # This handles normalized inverse computation, grid generation, and bilinear sampling
    warped_PA = kornia.geometry.transform.warp_perspective(
        PA, H, dsize=patch_size, mode='bilinear', padding_mode='zeros'
    )

    if not return_mask:
        return warped_PA

    ones = torch.ones_like(PA[:, :1, :, :])  # (B, 1, H, W)
    warped_ones = kornia.geometry.transform.warp_perspective(
        ones, H, dsize=patch_size, mode='bilinear', padding_mode='zeros'
    )
    mask = (warped_ones > 0.99).float()
    return warped_PA, mask


class HomographyModel(pl.LightningModule):
    def __init__(self): # hparams
        super(HomographyModel, self).__init__()
        # self.hparams = hparams
        self.model = Net()

    def forward(self, a):
        return self.model(a)

    def training_step(self, batch, batch_idx):
        stacked_patches, gt = batch
        delta = self.model(stacked_patches)
        loss = LossFn(delta, gt)
        logs = {"loss": loss}
        return {"loss": loss, "log": logs}

    def validation_step(self, batch):
        stacked_patches, gt = batch
        delta = self.model(stacked_patches)
        loss = LossFn(delta, gt)
        return {"val_loss": loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        logs = {"val_loss": avg_loss}
        return {"avg_val_loss": avg_loss, "log": logs}


class UnsupervisedHomographyModel(nn.Module):
    """
    Unsupervised Deep Homography Model.
    Combines regression network with TensorDLT and Spatial Transformer for photometric loss.
    
    Architecture:
    1. Regression network (VGGNet) predicts H4Pt from stacked patches
    2. TensorDLT converts H4Pt + CA corners to 3x3 homography H
    3. Spatial Transformer warps PA using H
    4. Photometric loss compares warped PA with PB
    """
    
    def __init__(self, dropout=0.3):
        """
        Args:
            dropout: Dropout rate for regression network
        """
        super(UnsupervisedHomographyModel, self).__init__()
        self.regression_net = Net(dropout=dropout)
    
    def forward(self, stacked_patches, PA, return_mask=False):
        """
        Forward pass for unsupervised model.
        
        Per the paper: no clamping on predictions. Stability comes from
        small learning rate and zero-initialized H4Pt guess (Section IV.B).
        
        Args:
            stacked_patches: Stacked patches (PA, PB) with shape (B, H, W, 2*C)
            PA: Patch A with shape (B, C, H, W)
        
        Returns:
            H4Pt_pred: Predicted 4-point homography (B, 8)
            warped_PA: Warped patch A (B, C, H, W)
            H: Full 3x3 homography matrix (B, 3, 3)
        """
        # Get H4Pt prediction from regression network (no clamping per paper)
        H4Pt_pred = self.regression_net(stacked_patches)  # (B, 8)
        
        # Build LOCAL patch corners (0-based) — the homography must be in the
        # same coordinate system as the pixels of PA (0..W, 0..H).
        B = PA.shape[0]
        H_patch, W_patch = PA.shape[2], PA.shape[3]
        CA_local = torch.tensor([
            [0,       0],
            [W_patch, 0],
            [0,       H_patch],
            [W_patch, H_patch]
        ], dtype=torch.float32, device=PA.device).unsqueeze(0).expand(B, -1, -1)
        
        # Convert H4Pt prediction to target corners in local coords
        CB_local = CA_local + H4Pt_pred.reshape(-1, 4, 2)  # (B, 4, 2)
        
        # Compute 3x3 homography using TensorDLT (in local patch coords).
        # H maps CA_local -> CB_local (i.e., "A to B" corner mapping).
        H = TensorDLT(CA_local, CB_local, device=PA.device)  # (B, 3, 3)

        # IMPORTANT (direction):
        # In our data generation, PB is extracted from an image that is warped with the
        # inverse homography (see `generate_homography_pair`: it warps IA with H_BA = inv(H_AB)).
        # Kornia/OpenCV-style warpers typically use inverse-mapping internally (dst -> src).
        # To make PhotometricLoss(warp(PA), PB) consistent with the H4Pt label (CB-CA),
        # we warp PA using H_BA = inv(H_AB).
        # Use torch.linalg.inv when available; fall back for older torch builds.
        try:
            H_warp = torch.linalg.inv(H)
        except AttributeError:
            H_warp = torch.inverse(H)

        # Warp PA using spatial transformer
        patch_size = (H_patch, W_patch)
        if return_mask:
            warped_PA, mask = SpatialTransformer(PA, H_warp, patch_size=patch_size, return_mask=True)
            return H4Pt_pred, warped_PA, H, mask

        warped_PA = SpatialTransformer(PA, H_warp, patch_size=patch_size, return_mask=False)
        return H4Pt_pred, warped_PA, H


class Net(nn.Module):
    """
    Regression HomographyNet per paper: 8 conv layers (64,64,64,64,128,128,128,128),
    BatchNorm + ReLU, maxpool (2x2, stride 2) after every two convs (3 maxpool total),
    then FC 1024 and FC 8. Dropout 0.5 after final conv and after first FC.
    Input: 128x128x6 (RGB) or 128x128x2 (grayscale), Output: 8 real-valued H4Pt parameters.
    Architecture follows "Deep Image Homography Estimation" (DeTone et al., 2016).
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        # 8 conv layers: 64, 64, 64, 64, 128, 128, 128, 128 with BatchNorm
        self.conv1 = nn.Conv2d(6, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.conv7 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn7 = nn.BatchNorm2d(128)
        self.conv8 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn8 = nn.BatchNorm2d(128)
        # After 3 max pooling layers: 128/2/2/2 = 16, so 16x16x128 = 32768
        self.fc1 = nn.Linear(128 * 16 * 16, 1024)
        self.fc2 = nn.Linear(1024, 8)
        
        #############################
        # You will need to change the input size and output
        # size for your Spatial transformer network layer!
        #############################
        # Spatial transformer localization-network
        self.localization = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
        )

        # Regressor for the 3 * 2 affine matrix
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 3 * 3, 32), nn.ReLU(True), nn.Linear(32, 3 * 2)
        )

        # Initialize the weights/bias with identity transformation
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    #############################
    # You will need to change the input size and output
    # size for your Spatial transformer network layer!
    #############################
    def stn(self, x):
        "Spatial transformer network forward function"
        xs = self.localization(x)
        xs = xs.view(-1, 10 * 3 * 3)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(theta, x.size())
        x = F.grid_sample(x, grid)

        return x

    def forward(self, x):
        """
        Input:
        xa is a MiniBatch of the image a
        xb is a MiniBatch of the image b
        Outputs:
        out - output of the network
        """
        #############################
        # Fill your network structure of choice here!
        #############################
        x = x.permute(0, 3, 1, 2)

        # According to paper: 8 conv layers with max pooling after every 2 convolutions
        # Max pooling after Conv2, Conv4, Conv6 (3 max pooling layers total)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)  # 128x128 -> 64x64
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.max_pool2d(x, 2)  # 64x64 -> 32x32
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = F.max_pool2d(x, 2)  # 32x32 -> 16x16
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        # No max pooling after Conv8! Final spatial size: 16x16x128
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        return x
