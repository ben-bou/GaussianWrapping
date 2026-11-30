#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
import torch
from torch import nn
import numpy as np
from gaussian_wrapping.utils.graphics_utils import getWorld2View2, getProjectionMatrix, rotation_6d_to_matrix

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]

        if gt_alpha_mask is not None:
            # self.original_image *= gt_alpha_mask.to(self.data_device)
            self.gt_mask = gt_alpha_mask.to(self.data_device)
        else:
            # self.original_image *= torch.ones((1, self.image_height, self.image_width), device=self.data_device)
            self.gt_mask = None

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        # Store base pose (from VGGT-omega) as non-learnable buffers
        self.base_world_view_transform = self.world_view_transform.clone().detach()

        # Learnable pose residual: 3D translation + 6D rotation (9 params)
        # None for the reference/anchor camera (fixed pose)
        self.pose_residual = None
        self.pose_refinement_enabled = False

        self.Fx = self.image_width / (2 * math.tan(self.FoVx / 2.))
        self.Fy = self.image_height / (2 * math.tan(self.FoVy / 2.))
        self.Cx = float(self.image_width - 1) / 2
        self.Cy = float(self.image_height - 1) / 2

        # self.gt_mask = None

    def apply_pose_residual(self):
        """
        Recompute world_view_transform, full_proj_transform, camera_center
        from base pose + learned se(3)-like residual (3 trans + 6D rot).
        Must be called before rendering when pose_refinement_enabled is True.
        """
        if not self.pose_refinement_enabled or self.pose_residual is None:
            return

        dx = self.pose_residual[:3]      # (3,) translation delta
        drot = self.pose_residual[3:9]   # (6,) rotation delta in 6D representation

        # Build delta rotation from 6D representation
        identity_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=drot.device, dtype=drot.dtype)
        rot = rotation_6d_to_matrix((drot + identity_6d).unsqueeze(0)).squeeze(0) # (3, 3)

        # Build delta transform (camera-to-world convention)
        delta = torch.cat([
            torch.cat([rot, dx.unsqueeze(-1)], dim=1),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=self.data_device, dtype=self.world_view_transform.dtype)
        ], dim=0)

        # Base world-to-view (4, 4)
        base_w2v = self.base_world_view_transform

        # Convert base w2v to camera-to-world, apply delta, convert back
        base_c2w = torch.linalg.inv(base_w2v)
        c2w_corrected = base_c2w @ delta  # right-multiply on c2w
        w2v_corrected = torch.linalg.inv(c2w_corrected)

        self.world_view_transform = w2v_corrected
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0) @ self.projection_matrix.unsqueeze(0)
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    @property
    def gray_image(self):
        return (
            0.299 * self.original_image[0]  # (H, W)
            + 0.587 * self.original_image[1]  # (H, W)
            + 0.114 * self.original_image[2]  # (H, W)
        ).unsqueeze(0)  # (1, H, W)

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
