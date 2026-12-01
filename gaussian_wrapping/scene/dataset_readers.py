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

import os
import sys
from PIL import Image
from typing import NamedTuple, Optional
from gaussian_wrapping.scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from gaussian_wrapping.utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from gaussian_wrapping.utils.sh_utils import SH2RGB
from gaussian_wrapping.scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    mask: Optional[Image.Image] = None

class SceneInfo(NamedTuple):
    point_cloud: Optional[BasicPointCloud]
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: Optional[str]

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def _find_mask_file(masks_folder, image_name):
    """Auto-detect mask file extension for the given image base name."""
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        candidate = os.path.join(masks_folder, image_name + ext)
        if os.path.isfile(candidate):
            return candidate
    return None


def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, masks_folder=None):
    cam_infos = []
    n_masks_found = 0
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = Path(image_path).stem
        image = Image.open(image_path)

        # Load mask if masks_folder is provided (auto-detect file extension)
        mask = None
        if masks_folder is not None:
            mask_path = _find_mask_file(masks_folder, image_name)
            if mask_path is not None:
                mask = Image.open(mask_path).convert("L")
                n_masks_found += 1

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height,
                              mask=mask)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    if masks_folder is not None:
        print(f"[INFO] Masks: found {n_masks_found}/{len(cam_extrinsics)} in {masks_folder}")
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, llffhold=8, ply_output_path=None, masks_folder=None):
    # NOTE: There is a slight naming difference in the PGSR pre-processing
    print('Loading Colmap Scene Info')
    sparse_folder_possibilities = ["sparse", "sparse/0/"]
    for sparse_folder in sparse_folder_possibilities:
        #try:
            try:
                cameras_extrinsic_file = os.path.join(path, f"{sparse_folder}", "images.bin")
                cameras_intrinsic_file = os.path.join(path, f"{sparse_folder}", "cameras.bin")
                cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
                cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
            except:
                cameras_extrinsic_file = os.path.join(path, f"{sparse_folder}", "images.txt")
                cameras_intrinsic_file = os.path.join(path, f"{sparse_folder}", "cameras.txt")
                cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
                cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

            reading_dir = "images" if images == None else images
            cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), masks_folder=os.path.join(path, masks_folder))
            cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

            if eval:
                train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
                test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
            else:
                train_cam_infos = cam_infos
                test_cam_infos = []

            nerf_normalization = getNerfppNorm(train_cam_infos)

            bin_path = os.path.join(path, f"{sparse_folder}", "points3D.bin")

            xyz, rgb, _ = read_points3D_binary(bin_path)
            pcd = BasicPointCloud(
                points=xyz.astype(np.float32),
                colors=rgb / 255.0,
                normals=np.zeros_like(xyz, dtype=np.float32),
            )

            ply_path = None
            if ply_output_path is not None:
                os.makedirs(os.path.dirname(os.path.abspath(ply_output_path)), exist_ok=True)
                storePly(ply_output_path, xyz, rgb)
                ply_path = ply_output_path

            scene_info = SceneInfo(point_cloud=pcd,
                                train_cameras=train_cam_infos,
                                test_cameras=test_cam_infos,
                                nerf_normalization=nerf_normalization,
                                ply_path=ply_path)
            return scene_info
        #except:
        #    pass
    raise ValueError(f"Could not find Colmap scene info in {path}")

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            file_path = frame["file_path"]
            if not file_path.endswith(extension):
                file_path += extension
            cam_name = os.path.join(path, file_path)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = np.concatenate([norm_data[:,:,:3], norm_data[:, :, 3:4]], axis=2)
            image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGBA")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))

    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png", ply_output_path=None):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    existing_ply_path = os.path.join(path, "points3d.ply")
    if os.path.exists(existing_ply_path):
        try:
            pcd = fetchPly(existing_ply_path)
        except Exception:
            pcd = None
        ply_path = existing_ply_path
    else:
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        colors = SH2RGB(shs)
        pcd = BasicPointCloud(
            points=xyz.astype(np.float32),
            colors=colors,
            normals=np.zeros((num_pts, 3), dtype=np.float32),
        )

        ply_path = None
        if ply_output_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(ply_output_path)), exist_ok=True)
            storePly(ply_output_path, xyz, colors * 255)
            ply_path = ply_output_path

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo
}
