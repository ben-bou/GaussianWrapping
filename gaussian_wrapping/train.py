import os
import sys
import gc
import yaml
from functools import partial
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
SUBMODULES_DIR = os.path.join(ROOT_DIR, 'submodules')
sys.path.append(ROOT_DIR)
sys.path.append(SUBMODULES_DIR)
sys.path.append(os.path.join(SUBMODULES_DIR, 'Depth-Anything-V2'))

import torch
import torch.nn as nn
from random import randint
from gaussian_wrapping.utils.loss_utils import l1_loss, L1_loss_appearance, get_img_grad_weight
from fused_ssim import fused_ssim

from gaussian_wrapping.gaussian_renderer import network_gui
from gaussian_wrapping.gaussian_renderer import render_imp
from gaussian_wrapping.scene import Scene, GaussianModel
from gaussian_wrapping.utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from argparse import ArgumentParser, Namespace, BooleanOptionalAction
from gaussian_wrapping.arguments import ModelParams, PipelineParams, OptimizationParams
try:
    import wandb
    WANDB_FOUND = True
except ImportError:
    WANDB_FOUND = False

import numpy as np
import time

from gaussian_wrapping.utils.geometry_utils import depth_to_normal, depth_to_normal_with_mask
from gaussian_wrapping.utils.log_utils import log_normal_field_training_progress
from gaussian_wrapping.utils.general_utils import get_expon_lr_func
from gaussian_wrapping.utils.graphics_utils import rotation_6d_to_matrix
from gaussian_wrapping.regularization.regularizer.normal_field import (
    initialize_normal_field,
    compute_normal_field_regularization,
    reset_normal_field_state_at_next_iteration,
    densify_normal_field,
    prune_non_maximal_gaussians,
)
from gaussian_wrapping.regularization.regularizer.depth_order import (
    initialize_depth_order_supervision,
    compute_depth_order_regularization,
)
from gaussian_wrapping.regularization.regularizer.multiview import (
    initialize_multiview_regularization,
    compute_multiview_regularization,
)
from gaussian_wrapping.regularization.regularizer.mesh_in_the_loop import (
    initialize_mesh_in_the_loop_regularization,
    compute_mesh_in_the_loop_regularization,
    reset_milo_state_at_next_iteration,
)


def training(
    dataset, opt, pipe, 
    testing_iterations, saving_iterations, 
    checkpoint_iterations, checkpoint, 
    debug_from, args, 
    depth_order_config, normal_field_config, multiview_config, milo_config,
    log_interval,
    render_fn=None,
    multiview_render_fn=None,
    enable_gui=False,
):
    """Run the GaussianWrapping optimization loop.

    ``render_fn`` and ``multiview_render_fn`` are passed explicitly so that this
    function can be called from a library context (see
    :func:`gaussian_wrapping.api.run_training`) without relying on globals that
    are only defined in the command line entry point.

    Returns
    -------
    (Scene, GaussianModel)
        The trained scene and Gaussian model.
    """
    if render_fn is None:
        raise ValueError(
            "training() requires an explicit render_fn. Use "
            "gaussian_wrapping.train.resolve_rasterizer() or "
            "gaussian_wrapping.api.run_training()."
        )

    # ---Prepare logger--- 
    run = prepare_output_and_logger(dataset, args)
    
    # ---Initialize scene and Gaussians---
    first_iter = 0
    use_mip_filter = not args.disable_mip_filter
    
    if args.use_normal_field:
        if normal_field_config["use_smallest_axis"]:
            n_gaussian_features = 1
        else:
            n_gaussian_features = 4
    else:
        n_gaussian_features = 0
    
    n_pivots_per_gaussian = milo_config["n_pivots_per_gaussian"] if args.milo else 2
    
    gaussians = GaussianModel(
        sh_degree=dataset.sh_degree, 
        use_mip_filter=use_mip_filter, 
        learn_occupancy=True if args.milo else False,
        use_appearance_network=args.decoupled_appearance,
        n_gaussian_features=n_gaussian_features,
        n_pivots_per_gaussian=n_pivots_per_gaussian,
        use_radegs_densification=True,
        use_unbounded_opacity=dataset.use_unbounded_opacity,
        use_exposure_compensation=args.exposure_compensation,
    )
    scene = Scene(dataset, gaussians)
    
    if args.exposure_compensation:
        n_cameras = len(scene.getTrainCameras().copy())
        print(f"[INFO] Using exposure compensation for {n_cameras} cameras.")
        gaussians.initialize_exposure_compensation(num_cameras=n_cameras)
    
    gaussians.training_setup(opt)
    print(f"[INFO] Using 3D Mip Filter: {gaussians.use_mip_filter}")
    print(f"[INFO] Using learnable SDF: {gaussians.learn_occupancy}")

    # ---Pose refinement setup (VGGT-X style: 3 trans + 6D rot per camera)---
    pose_params = []
    if args.use_pose_refinement:
        for i, cam in enumerate(scene.getTrainCameras()):
            if i == args.pose_reference_camera:
                cam.pose_residual = None  # anchor: fixed pose
                cam.pose_refinement_enabled = False
            else:
                cam.pose_residual = nn.Parameter(
                    torch.zeros(9, device=cam.world_view_transform.device)
                )
                cam.pose_refinement_enabled = True
                pose_params.append(cam.pose_residual)
        if pose_params:
            pose_optimizer = torch.optim.Adam(pose_params, lr=args.pose_lr_init, eps=1e-15)
            pose_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer=pose_optimizer,
                gamma=(args.pose_lr_final / args.pose_lr_init) ** (1.0 / args.pose_lr_max_steps),
            )
        else:
            pose_scheduler = None
    else:
        pose_optimizer = None
        pose_scheduler = None
    ema_pose_reg_loss_for_log = 0.0

    if args.use_normal_field:
        print(f"[INFO] Using {n_gaussian_features} learnable Gaussian features.")

    if args.dense_gaussians:
        print("[INFO] Using dense Gaussians.")
    if checkpoint:
        checkpoint_data = torch.load(checkpoint)
        if len(checkpoint_data) == 3:
            model_params, first_iter, pose_state = checkpoint_data
        else:
            model_params, first_iter = checkpoint_data
            pose_state = {}
        gaussians.restore(model_params, opt)

        # Restore pose residuals to matching cameras
        if pose_state:
            for cam in scene.getTrainCameras():
                if cam.uid in pose_state:
                    cam.pose_residual = nn.Parameter(pose_state[cam.uid].to(cam.world_view_transform.device))
                    cam.pose_refinement_enabled = True
        if args.use_normal_field:
            if first_iter > normal_field_config["start_iter"]:
                normal_field_config["start_iter"] = first_iter + 1
        if args.milo:
            if first_iter > milo_config["start_iter"]:
                milo_config["start_iter"] = first_iter + 1
        if args.multiview:
            if first_iter > multiview_config["start_multiview"]:
                multiview_config["start_multiview"] = first_iter + 1
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Initialize culling stats
    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
    gaussians.init_culling(len(scene.getTrainCameras().copy()))
    
    # Initialize 3D Mip filter
    if use_mip_filter:
        gaussians.compute_3D_filter(cameras=scene.getTrainCameras().copy())

    # Additional variables
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)
    viewpoint_stack = None
    all_viewpoints = None
    postfix_dict = {}
    ema_loss_for_log = 0.0
    ema_depth_normal_loss_for_log = 0.0
    
    # ---Prepare Normal Field Optimization---
    if args.use_normal_field:
        print("[INFO] Using Normal Field.")
        normal_field_state = initialize_normal_field(
            scene=scene,
            config=normal_field_config,
        )
        if normal_field_config["reset_normals_after_densification"]:
            print(f"[INFO] Normal features will be reset after densification.")
            print(f"        > Resetting normal directions: {normal_field_config['reset_normal_directions']}.")
            print(f"        > Resetting normal signs: {normal_field_config['reset_normal_signs']}.")
    ema_normal_field_alignment_loss_for_log = 0.0
    ema_front_pivots_visibility_loss_for_log = 0.0
    ema_back_pivots_occlusion_loss_for_log = 0.0
    ema_gaussian_flattening_loss_for_log = 0.0
    ema_sdf_and_normal_field_consistency_loss_for_log = 0.0

    # ---Prepare Multiview Regularization---
    if args.multiview:
        print("[INFO] Using multiview regularization.")
        multiview_state = initialize_multiview_regularization(
            scene=scene,
            pipe=pipe,
            kernel_size=dataset.kernel_size,
            multiview_config=multiview_config,
        )
    ema_multiview_loss_for_log = 0.0
    
    # ---Prepare Mesh-In-the-Loop Regularization---
    if args.milo:
        print(f"[INFO] Using mesh-in-the-loop regularization with {n_pivots_per_gaussian} pivots per Gaussian.")
        milo_state = initialize_mesh_in_the_loop_regularization(
            scene=scene,
            gaussians=gaussians,
            milo_config=milo_config,
        )
    ema_mesh_depth_loss_for_log = 0.0
    ema_mesh_normal_loss_for_log = 0.0
    ema_occupied_centers_loss_for_log = 0.0

    # ---Prepare Depth-Order Regularization---    
    if args.depth_order:
        print("[INFO] Using depth order regularization.")
        print(f"        > Using expected depth with depth_ratio {depth_order_config['depth_ratio']} for depth order regularization.")
        if depth_order_config["deactivate_depth_order_after"] > -1:
            print(f"        > Deactivating at iteration {depth_order_config['deactivate_depth_order_after']}.")
        depth_priors = initialize_depth_order_supervision(
            scene=scene,
            config=depth_order_config,
            device='cuda',
        )
    ema_depth_order_loss_for_log = 0.0
        
    # ---Log optimizable param groups---
    print(f"[INFO] Found {len(gaussians.optimizer.param_groups)} optimizable param groups:")
    n_total_params = 0
    for param in gaussians.optimizer.param_groups:
        name = param['name']
        n_params = len(param['params'])
        print(f"\n========== {name} ==========")
        print(f"Learning rate: {param['lr']}")
        print(f"Total number of param groups: {n_params}")
        for param_i in param['params']:
            print(f"   > Shape {param_i.shape}")
            n_total_params = n_total_params + param_i.numel()
    if gaussians.learn_occupancy:
        print(f"\n========== base_occupancy ==========")
        print(f"   > Not learnable")
        print(f"   > Shape {gaussians._base_occupancy.shape}")
    print(f"\nTotal number of optimizable parameters: {n_total_params}\n")
    
    # ---Start optimization loop---    
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):   

        if enable_gui:
            if network_gui.conn == None:
                network_gui.try_connect()
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                    if custom_cam != None:
                        net_image = render_imp(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    network_gui.send(net_image_bytes, dataset.source_path)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        # ---Update SH degree---
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # ---Select random viewpoint---
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_idx_stack = list(range(len(viewpoint_stack)))
            all_viewpoints = scene.getTrainCameras().copy()

        _random_view_idx = randint(0, len(viewpoint_stack)-1)
        viewpoint_idx = viewpoint_idx_stack.pop(_random_view_idx)
        viewpoint_cam = viewpoint_stack.pop(_random_view_idx)

        # ---Render scene---
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        reg_kick_on = iteration >= args.regularization_from_iter
        normal_field_kick_on = args.use_normal_field and (iteration >= normal_field_config["start_iter"])
        depth_order_kick_on = args.depth_order
        if args.depth_order and depth_order_config["deactivate_depth_order_after"] > -1:
            if iteration == depth_order_config["deactivate_depth_order_after"]:
                print(f"[INFO] Deactivating depth order regularization at iteration {iteration}.")
            depth_order_kick_on = depth_order_kick_on and (iteration < depth_order_config["deactivate_depth_order_after"])
        multiview_kick_on = args.multiview and (iteration >= multiview_config["start_multiview"])
        milo_kick_on = args.milo and (iteration >= milo_config["start_iter"])
        
        render_depth_in_forward_pass = (
            reg_kick_on 
            or normal_field_kick_on 
            or depth_order_kick_on
            or multiview_kick_on
            or milo_kick_on
        )
        
        # If depth-normal regularization or normal field regularization are active,
        # we use the rasterizer compatible with depth and normal rendering.
        render_pkg = render_fn(
            viewpoint_cam, gaussians.with_residual(viewpoint_cam), pipe, bg,
            require_coord=False, 
            require_depth=render_depth_in_forward_pass,
        )

        # ---Compute losses---
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"], render_pkg["viewspace_points"], 
            render_pkg["visibility_filter"], render_pkg["radii"]
        )
        gt_image = viewpoint_cam.original_image.cuda()
        if viewpoint_cam.gt_mask is not None:
            alpha_mask = viewpoint_cam.gt_mask.cuda()
            gt_image = gt_image * alpha_mask + bg.unsqueeze(-1).unsqueeze(-1) * (1.0 - alpha_mask)

        # Rendering loss
        if args.decoupled_appearance or args.exposure_compensation:
            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)
        else:
            Ll1 = l1_loss(image, gt_image)
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # ---Mask opacity regularization---
        # Encourage the rendered opacity to vanish in masked-out regions so
        # Gaussians are not placed there. Normalised by the number of masked
        # pixels so the gradient strength is independent of mask coverage.
        if args.use_mask_opacity_loss and viewpoint_cam.gt_mask is not None:
            rendered_opacity = render_pkg["mask"]  # (1, H, W) accumulated alpha
            inverse_mask = 1.0 - viewpoint_cam.gt_mask.cuda()  # 1 where masked out
            n_masked = inverse_mask.sum().clamp(min=1.0)
            mask_opacity_loss = (rendered_opacity * inverse_mask).sum() / n_masked
            loss = loss + args.mask_opacity_lambda * mask_opacity_loss

            if run is not None:
                run.log(
                    {"MaskOpacity/loss": mask_opacity_loss.item()},
                    step=iteration,
                )
                if (
                    WANDB_FOUND
                    and args.log_interval is not None
                    and iteration % args.log_interval == 0
                ):
                    alpha_np = rendered_opacity.squeeze().detach().cpu().numpy()
                    #alpha_np = np.uint8(255*alpha_np)
                    wandb_log_images_dict = {
                        "MaskOpacity/rendered_alpha": wandb.Image(
                            np.uint8(255*alpha_np),
                            caption=f"Rendered alpha iter {iteration}; Min: {alpha_np.min():.2f}, Max: {alpha_np.max():.2f}",
                            mode="L",
                        ),
                    }
                    run.log(wandb_log_images_dict, step=iteration)

        # ---Pose refinement regularization---
        if args.use_pose_refinement and iteration >= args.pose_refine_from_iter:
            pose_reg = 0.0
            for cam in scene.getTrainCameras():
                if cam.pose_residual is not None:
                    pose_reg = pose_reg + (cam.pose_residual ** 2).sum()
            loss = loss + args.pose_reg_lambda * pose_reg
            ema_pose_reg_loss_for_log = 0.4 * pose_reg.item() + 0.6 * ema_pose_reg_loss_for_log

        # Depth-Normal Consistency Regularization
        if reg_kick_on:
            if args.mask_depth_normal:
                reg_depth_ratio = 0.6
                
                # Blending that respects the median depthmap validity mask
                depth_blend = torch.where(
                    render_pkg["median_depth"] > 0,  # (1, H, W)
                    (1. - reg_depth_ratio) * render_pkg["expected_depth"] + reg_depth_ratio * render_pkg["median_depth"],  # (1, H, W)
                    render_pkg["median_depth"],  # (1, H, W)
                )
                
                depth_normal, valid_points = depth_to_normal_with_mask(viewpoint_cam, depth_blend)  # (3, H, W), (H, W)
                normal_error_map = 1 - torch.linalg.vecdot(render_pkg["normal"], depth_normal, dim=0)  # (H, W)
                depth_normal_loss = torch.where(valid_points.squeeze(), normal_error_map, torch.zeros_like(normal_error_map)).mean()
                depth_normal_loss = args.lambda_depth_normal * depth_normal_loss
                
            else:
                rendered_depth_to_normals: torch.Tensor = depth_to_normal(
                    viewpoint_cam, 
                    render_pkg["expected_depth"],  # 1, H, W
                    render_pkg["median_depth"],  # 1, H, W
                )  # 3, H, W or 2, 3, H, W
                rendered_normals: torch.Tensor = render_pkg["normal"]  # 3, H, W
            
                if rendered_depth_to_normals.ndim == 4:
                    # If shape is 2, 3, H, W
                    reg_depth_ratio = 0.6
                    normal_error_map = 1. - (rendered_normals[None] * rendered_depth_to_normals).sum(dim=1)  # 2, H, W
                    depth_normal_loss = args.lambda_depth_normal * (
                        (1. - reg_depth_ratio) * normal_error_map[0]  # (H, W)
                        + reg_depth_ratio * normal_error_map[1]  # (H, W)
                    )  # (H, W)
                else:
                    # If shape is 3, H, W
                    depth_normal_loss = args.lambda_depth_normal * (1 - (rendered_normals * rendered_depth_to_normals).sum(dim=0))  # (H, W)
            
            # Weight by image gradient as in PGSR
            if args.weight_by_img_grad:
                image_weight = get_img_grad_weight(img=gt_image)  # (H, W)
                image_weight = (1.0 - image_weight).clamp(min=0.0, max=1.0)  # (H, W)
                image_weight = image_weight ** 2  # (H, W)
                depth_normal_loss = depth_normal_loss * image_weight  # (H, W)
            
            depth_normal_loss = depth_normal_loss.mean()
            
            loss = loss + depth_normal_loss
            
        # Min scale regularization (from PGSR)
        if args.use_scale_loss:
            if visibility_filter.sum() > 0:
                min_scaling_loss = torch.sort(
                    gaussians.get_scaling_with_3D_filter[visibility_filter],  # (N_visible_gaussians, 3)
                    dim=-1
                ).values[..., 0]  # (N_visible_gaussians,)
                min_scaling_loss = args.scale_loss_weight * min_scaling_loss.mean()
                loss = loss + min_scaling_loss
            
        # Depth Order Regularization
        # > This loss relies on Depth-AnythingV2, and is not used in MILo paper.
        # > In the paper, MILo does not rely on any learned prior. 
        if depth_order_kick_on:
            if depth_order_config["depth_ratio"] < 1.:
                depth_for_depth_order = (
                    (1. - depth_order_config["depth_ratio"]) * render_pkg["expected_depth"]
                    + depth_order_config["depth_ratio"] * render_pkg["median_depth"]
                )
            else:
                depth_for_depth_order = render_pkg["median_depth"]
                
            depth_prior_loss, _, do_supervision_depth, lambda_depth_order = compute_depth_order_regularization(
                iteration=iteration,
                rendered_depth=depth_for_depth_order,
                depth_priors=depth_priors,
                viewpoint_idx=viewpoint_idx,
                gaussians=gaussians,
                config=depth_order_config,
            )
                
            loss = loss + depth_prior_loss
            depth_order_kick_on = lambda_depth_order > 0
            
        # Multiview Regularization
        if multiview_kick_on:
            
            if multiview_render_fn is None:
                multiview_render_pkg = render_pkg
            else:
                multiview_render_pkg = multiview_render_fn(
                    viewpoint_cam, gaussians, pipe, bg,
                    require_coord=False, 
                    require_depth=True,
                )
            
            multiview_render_pkg = compute_multiview_regularization(
                iteration=iteration,
                scene=scene,
                render_pkg=multiview_render_pkg,
                viewpoint_cam=viewpoint_cam,
                viewpoint_idx=viewpoint_idx,
                gaussians=gaussians,
                render_func=render_fn,
                pipe=pipe,
                background=bg,
                multiview_config=multiview_config,
                multiview_state=multiview_state,
                kernel_size=dataset.kernel_size,
                rasterizer=args.rasterizer,
            )
            multiview_loss = multiview_render_pkg["multiview_loss"] * args.multiview_factor
            loss = loss + multiview_loss
        
        # Normal Field Regularization
        if normal_field_kick_on:
            if args.detach_gaussian_rendering:
                detached_render_pkg = {
                    "render": render_pkg["render"].detach(),
                    "median_depth": render_pkg["median_depth"].detach(),
                    "expected_depth": render_pkg["expected_depth"].detach(),
                    "normal": render_pkg["normal"].detach(),
                }
            
            normal_field_render_pkg = compute_normal_field_regularization(
                iteration=iteration,
                render_pkg=detached_render_pkg if args.detach_gaussian_rendering else render_pkg,
                viewpoint_cam=viewpoint_cam,
                viewpoint_idx=viewpoint_idx,
                gaussians=gaussians,
                scene=scene,
                pipe=pipe,
                background=bg,
                kernel_size=dataset.kernel_size,
                config=normal_field_config,
                normal_field_state=normal_field_state,
                render_func=partial(render_fn, require_coord=False, require_depth=True),
                args=args,
            )
            normal_field_loss = normal_field_render_pkg["normal_field_loss"]
            loss = loss + normal_field_loss
            
            normal_field_alignment_loss = normal_field_render_pkg["normal_field_alignment_loss"]
            front_pivots_visibility_loss = normal_field_render_pkg["front_pivots_visibility_loss"]
            back_pivots_occlusion_loss = normal_field_render_pkg["back_pivots_occlusion_loss"]
            gaussian_flattening_loss = normal_field_render_pkg["gaussian_flattening_loss"]
            sdf_and_normal_field_consistency_loss = normal_field_render_pkg["sdf_and_normal_field_consistency_loss"]
            
        # Mesh-In-the-Loop Regularization
        if milo_kick_on:
            milo_pkg = compute_mesh_in_the_loop_regularization(
                iteration=iteration,
                train_cameras=all_viewpoints,
                viewpoint_cam=viewpoint_cam,
                viewpoint_idx=viewpoint_idx,
                render_pkg=render_pkg,
                gaussians=gaussians,
                pipe=pipe,
                background=bg,
                kernel_size=dataset.kernel_size,
                milo_config=milo_config,
                milo_state=milo_state,
                args=args,
            )
            milo_loss = milo_pkg["milo_loss"]
            loss = loss + milo_loss
            
            mesh_depth_loss = milo_pkg["mesh_depth_loss"]
            mesh_normal_loss = milo_pkg["mesh_normal_loss"]
            occupied_centers_loss = milo_pkg["occupied_centers_loss"]
        
        # ---Backward pass---
        loss.backward()


        iter_end.record()

        with torch.no_grad():
            # ---Logging---
            (
                postfix_dict,
                ema_loss_for_log, 
                ema_depth_normal_loss_for_log, 
                ema_normal_field_alignment_loss_for_log,
                ema_front_pivots_visibility_loss_for_log,
                ema_back_pivots_occlusion_loss_for_log,
                ema_gaussian_flattening_loss_for_log,
                ema_sdf_and_normal_field_consistency_loss_for_log,
                ema_depth_order_loss_for_log,
                ema_multiview_loss_for_log,
                ema_mesh_depth_loss_for_log,
                ema_mesh_normal_loss_for_log,
                ema_occupied_centers_loss_for_log,
            ) = log_normal_field_training_progress(
                args, iteration, log_interval, progress_bar, run,
                scene, gaussians, pipe, opt, bg,
                viewpoint_idx, viewpoint_cam, render_pkg, 
                normal_field_render_pkg if normal_field_kick_on else None, 
                milo_pkg if milo_kick_on else None,
                do_supervision_depth if depth_order_kick_on else None,
                reg_kick_on, normal_field_kick_on, depth_order_kick_on, multiview_kick_on, milo_kick_on,
                loss, depth_normal_loss if reg_kick_on else None, 
                normal_field_alignment_loss if normal_field_kick_on else None,
                front_pivots_visibility_loss if normal_field_kick_on else None,
                back_pivots_occlusion_loss if normal_field_kick_on else None,
                gaussian_flattening_loss if normal_field_kick_on else None,
                sdf_and_normal_field_consistency_loss if normal_field_kick_on else None,
                depth_prior_loss if depth_order_kick_on else None,
                multiview_loss if multiview_kick_on else None,
                mesh_depth_loss if milo_kick_on else None,
                mesh_normal_loss if milo_kick_on else None,
                occupied_centers_loss if milo_kick_on else None,
                normal_field_config if normal_field_kick_on else None, 
                milo_config if milo_kick_on else None,
                postfix_dict, ema_loss_for_log, ema_depth_normal_loss_for_log, 
                ema_normal_field_alignment_loss_for_log,
                ema_front_pivots_visibility_loss_for_log,
                ema_back_pivots_occlusion_loss_for_log,
                ema_gaussian_flattening_loss_for_log,
                ema_sdf_and_normal_field_consistency_loss_for_log,
                ema_depth_order_loss_for_log, 
                ema_multiview_loss_for_log,
                ema_mesh_depth_loss_for_log,
                ema_mesh_normal_loss_for_log,
                ema_occupied_centers_loss_for_log,
                testing_iterations, saving_iterations, render_fn,
            )
            
            if iteration % 100 == 0:
                if dataset.use_unbounded_opacity:
                    _opacity = gaussians.get_opacity_with_3D_filter.detach()
                    _contribution = gaussians.get_contribution(viewpoint_cam).detach()
                    print(f"Min contribution: {_contribution.min()}, Max contribution: {_contribution.max()}")
                    print(f"Min opacity: {_opacity.min()}, Max opacity: {_opacity.max()}")

            # ---Densification---
            gaussians_have_changed = False
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats_radegs(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    if not args.use_max_size_threshold:
                        size_threshold = None
                    gaussians.densify_and_prune_radegs(
                        opt.densify_grad_threshold, 0.05, scene.cameras_extent, size_threshold, 
                        use_abs_grad=args.use_abs_grad_for_densification,
                        viewpoint_cameras=scene.getTrainCameras().copy(),
                    )
                    gaussians_have_changed = True
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras().copy()
                        )
                    else:
                        gaussians.reset_3D_filter()
                        
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    
            # ---Non-maximal pruning---
            if iteration in args.non_maximal_pruning_iterations:
                print(f"[INFO] Pruning non-maximal Gaussians at iteration {iteration+1}.")
                print(f"        > Number of Gaussians before pruning: {gaussians._xyz.shape[0]}.")
                prune_non_maximal_gaussians(
                    gaussians=gaussians,
                    cameras=scene.getTrainCameras().copy(),
                    pipe=pipe,
                    background=bg,
                )
                gaussians_have_changed = True
                print(f"        > Number of Gaussians after pruning: {gaussians._xyz.shape[0]}.")
                if use_mip_filter:
                    gaussians.compute_3D_filter(
                        cameras=scene.getTrainCameras().copy()
                    )
                
            # ---Normal Field Densification---
            if args.use_normal_field:
                cond_1 = (
                    normal_field_kick_on 
                    and normal_field_config["use_densification"]
                )
                cond_2 = (
                    (iteration+1 >= normal_field_config["start_iter_densification"])
                    and (iteration+1 <= normal_field_config["end_iter_densification"])
                )
                cond_3 = (
                    (iteration+1 - normal_field_config["start_iter_densification"]) % normal_field_config["densify_every_n_iterations"] == 0
                )
                if cond_1 and cond_2 and cond_3:
                    print(f"[INFO] Densifying normal field at iteration {iteration+1}.")
                    print(f"        > Using normalization method: {normal_field_config['densification_normalization_method']}.")
                    print(f"        > Using normal computed from: {normal_field_config['densification_normal_to_use']}.")
                    print(f"        > Using normal errors quantile: {normal_field_config['densification_normal_errors_quantile']}.")
                    print(f"        > Maintaining constant volume: {normal_field_config['maintain_constant_volume']}.")
                    print(f"        > Number of Gaussians before densification: {gaussians._xyz.shape[0]}.")
                    densify_normal_field(
                        iteration=iteration, 
                        gaussians=gaussians, 
                        cameras=scene.getTrainCameras().copy(),
                        scene=scene, 
                        pipe=pipe, 
                        background=bg, 
                        kernel_size=dataset.kernel_size, 
                        config=normal_field_config,
                        normal_field_state=normal_field_state, 
                        render_func=render_fn, 
                        args=args,
                        maintain_constant_volume=normal_field_config["maintain_constant_volume"],
                    )
                    gaussians_have_changed = True
                    print(f"        > Number of Gaussians after densification: {gaussians._xyz.shape[0]}.")
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras().copy()
                        )
                        
                    if normal_field_config["reset_normals_after_densification"]:
                        print(f"[INFO] Resetting normal features after densification.")
                        gaussians.reset_normal_features(
                            reset_directions=normal_field_config["reset_normal_directions"],
                            reset_signs=normal_field_config["reset_normal_signs"],
                        )
                        
            # ---Normal field pruning---
            if args.use_normal_field:
                cond_1 = (
                    normal_field_kick_on 
                    and normal_field_config["use_pruning"]
                )
                cond_2 = (
                    (iteration+1 >= normal_field_config["start_iter_pruning"])
                    and (iteration+1 <= normal_field_config["end_iter_pruning"])
                )
                cond_3 = (
                    (iteration+1 - normal_field_config["start_iter_pruning"]) % normal_field_config["prune_every_n_iterations"] == 0
                )
                if cond_1 and cond_2 and cond_3:
                    print(f"[INFO] Pruning non-maximal Gaussians at iteration {iteration+1}.")
                    print(f"        > Number of Gaussians before pruning: {gaussians._xyz.shape[0]}.")
                    prune_non_maximal_gaussians(
                        gaussians=gaussians,
                        cameras=scene.getTrainCameras().copy(),
                        pipe=pipe,
                        background=bg,
                    )
                    gaussians_have_changed = True
                    print(f"        > Number of Gaussians after pruning: {gaussians._xyz.shape[0]}.")
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras().copy()
                        )

            # ---Reset Normal field state if Gaussians have changed---
            if normal_field_kick_on and gaussians_have_changed:
                normal_field_state = reset_normal_field_state_at_next_iteration(normal_field_state)
            
            # ---Reset MILO state if Gaussians have changed---
            if milo_kick_on and gaussians_have_changed:
                milo_state = reset_milo_state_at_next_iteration(milo_state)
            
            # ---Update 3D Mip Filter---
            if use_mip_filter and (iteration > opt.densify_until_iter) and (
                (iteration == args.warn_until_iter)
                or (iteration % args.update_mip_filter_every == 0)
            ):
                if iteration < opt.iterations - args.update_mip_filter_every:
                    gaussians.compute_3D_filter(cameras=scene.getTrainCameras().copy())
                else:
                    print(f"[INFO] Skipping 3D Mip Filter update at iteration {iteration}")

            # ---Optimizer step---
            if iteration < opt.iterations:
                if gaussians.use_appearance_network or gaussians.use_exposure_compensation:
                    gaussians.optimizer.step()
                else:
                    visible = radii>0
                    gaussians.optimizer.step(visible, radii.shape[0])

                # ---Pose optimizer step---
                if pose_optimizer is not None and iteration >= args.pose_refine_from_iter and iteration < args.pose_refine_until_iter:
                    pose_optimizer.step()

                gaussians.optimizer.zero_grad(set_to_none = True)
                if pose_optimizer is not None:
                    pose_optimizer.zero_grad(set_to_none=True)

                # ---Pose LR scheduling---
                if pose_scheduler is not None and iteration >= args.pose_refine_from_iter and iteration < args.pose_refine_until_iter:
                    pose_scheduler.step()

                # ---Freeze poses after threshold---
                if iteration >= args.freeze_poses_after_iter:
                    for cam in scene.getTrainCameras():
                        if cam.pose_residual is not None:
                            cam.pose_residual.requires_grad_(False)

            # ---Save checkpoint---
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                pose_state = {cam.uid: cam.pose_residual.detach().clone() for cam in scene.getTrainCameras() if cam.pose_residual is not None}
                torch.save((gaussians.capture(), iteration, pose_state), scene.model_path + "/chkpnt" + str(iteration) + ".pth")  
                
        if iteration % 100 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    print('Num of Gaussians: %d'%(gaussians._xyz.shape[0]))
    
    # ---Phase 2: Test view pose alignment (VGGT-X style)---
    run_pose_alignment(
        scene=scene,
        gaussians=gaussians,
        args=args,
        opt=opt,
        pipe=pipe,
        render_fn=render_fn,
        bg=bg,
        run=run,
        log_interval=log_interval,
        dataset=dataset,
    )
    
    if WANDB_FOUND:
        run.finish()
    
    return scene, gaussians


def run_pose_alignment(
    scene, gaussians, args, opt, pipe, render_fn, bg, run, log_interval, dataset
):
    """Run Phase 2 test view pose alignment (VGGT-X style).

    After main Gaussian training completes, swaps test cameras into the
    training position, freezes all Gaussian parameters, and optimizes only
    the per-camera pose residuals against the frozen Gaussians using the
    photometric loss. Refined poses are saved to refined_poses.pt.
    """
    if not args.pose_alignment_enabled:
        return

    print("[INFO] Starting test view pose alignment (Phase 2).")

    # Recreate background (same logic as training)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    bg = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Lazy imports for alignment losses
    from gaussian_wrapping.utils.loss_utils import l1_loss
    from fused_ssim import fused_ssim
    from gaussian_wrapping.utils.general_utils import get_expon_lr_func

    # Save original camera lists
    original_train_cameras = scene.getTrainCameras().copy()
    original_test_cameras = scene.getTestCameras().copy()

    # Swap: test cameras become training cameras for alignment
    scene.train_cameras[1.0] = original_test_cameras

    # Set up pose residuals on test cameras (now training)
    pose_params = []
    for i, cam in enumerate(scene.getTrainCameras()):
        if i == args.pose_alignment_reference_camera:
            cam.pose_residual = None  # anchor
            cam.pose_refinement_enabled = False
        else:
            cam.pose_residual = nn.Parameter(
                torch.zeros(9, device=cam.world_view_transform.device)
            )
            cam.pose_refinement_enabled = True
            pose_params.append(cam.pose_residual)

    # Freeze all Gaussian parameters
    for param_group in gaussians.optimizer.param_groups:
        param_group['lr'] = 0.0

    # Add pose alignment optimizer (separate from Gaussian optimizer)
    if pose_params:
        pose_optimizer = torch.optim.Adam(pose_params, lr=args.pose_alignment_lr_init, eps=1e-15)
        pose_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=pose_optimizer,
            gamma=(args.pose_alignment_lr_final / args.pose_alignment_lr_init) ** (1.0 / args.pose_alignment_lr_max_steps),
        )
    else:
        pose_optimizer = None
        pose_scheduler = None

    # Alignment loop with logging (mirrors Phase 1)
    from tqdm import tqdm
    alignment_bar = tqdm(
        range(1, args.pose_alignment_iterations + 1),
        desc="Pose alignment"
    )
    ema_alignment_loss_for_log = 0.0
    ema_pose_reg_for_log = 0.0

    for alignment_iter in alignment_bar:
        # Select random test camera (now in train_cameras)
        _random_view_idx = randint(0, len(scene.getTrainCameras()) - 1)
        viewpoint_cam = scene.getTrainCameras()[_random_view_idx]

        # Render
        render_pkg = render_fn(
            viewpoint_cam, gaussians.with_residual(viewpoint_cam), pipe, bg,
            require_coord=False,
            require_depth=False,
        )
        image = render_pkg["render"]

        # GT image (3-channel RGB)
        gt_image = viewpoint_cam.original_image.cuda()[0:3, :, :]
        if viewpoint_cam.gt_mask is not None:
            alpha_mask = viewpoint_cam.gt_mask.cuda()
            gt_image = gt_image * alpha_mask + bg.unsqueeze(-1).unsqueeze(-1) * (1.0 - alpha_mask)

        # Photometric loss only (no regularizers)
        Ll1 = l1_loss(image, gt_image)
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # Pose residual penalty
        pose_reg = 0.0
        for cam in scene.getTrainCameras():
            if cam.pose_residual is not None:
                pose_reg = pose_reg + (cam.pose_residual ** 2).sum()
        loss = loss + args.pose_alignment_reg_lambda * pose_reg

        # EMA smoothing (same 0.4/0.6 factor as Phase 1)
        ema_alignment_loss_for_log = 0.4 * loss.item() + 0.6 * ema_alignment_loss_for_log
        ema_pose_reg_for_log = 0.4 * pose_reg.item() + 0.6 * ema_pose_reg_for_log

        # Progress bar postfix (mirrors Phase 1)
        postfix_dict = {
            "AlignLoss": f"{ema_alignment_loss_for_log:.7f}",
            "PoseReg": f"{ema_pose_reg_for_log:.7f}",
        }
        alignment_bar.set_postfix(postfix_dict)
        alignment_bar.update(1)

        # Wandb logging every log_interval (mirrors Phase 1)
        if WANDB_FOUND and log_interval is not None and alignment_iter % log_interval == 0:
            wandb_log_dict = {
                "Alignment/Loss": ema_alignment_loss_for_log,
                "Alignment/PoseReg": ema_pose_reg_for_log,
            }

            # Pose residual norms (same as Phase 1's PoseResidual/* logging)
            residuals = [
                cam.pose_residual
                for cam in scene.getTrainCameras()
                if cam.pose_residual is not None
            ]
            if residuals:
                stacked = torch.stack(residuals)
                trans_norms = stacked[:, :3].norm(dim=-1)
                rot_norms = stacked[:, 3:9].norm(dim=-1)
                wandb_log_dict["PoseResidual/translation_mean"] = trans_norms.mean().item()
                wandb_log_dict["PoseResidual/translation_max"] = trans_norms.max().item()
                wandb_log_dict["PoseResidual/rotation_mean"] = rot_norms.mean().item()
                wandb_log_dict["PoseResidual/rotation_max"] = rot_norms.max().item()

            # Log images (Rendered RGB vs GT RGB)
            wandb_log_images_dict = {
                "Alignment/Rendered RGB": wandb.Image(
                    image.detach().permute(1, 2, 0).cpu().numpy(),
                    caption=f"Rendered RGB iter {alignment_iter}"
                ),
                "Alignment/GT RGB": wandb.Image(
                    gt_image.detach().permute(1, 2, 0).cpu().numpy(),
                    caption=f"GT RGB iter {alignment_iter}"
                ),
            }
            run.log(wandb_log_dict, step=alignment_iter)
            run.log(wandb_log_images_dict, step=alignment_iter)

        # Backward + step ONLY pose optimizer
        loss.backward()
        if alignment_iter < args.pose_alignment_iterations:
            pose_optimizer.step()
            pose_optimizer.zero_grad(set_to_none=True)

            # LR decay
            if pose_scheduler is not None:
                pose_scheduler.step()

    alignment_bar.close()

    # Save refined poses
    save_path = args.pose_alignment_save_path or args.model_path
    os.makedirs(save_path, exist_ok=True)
    refined_poses = {}
    for cam in scene.getTrainCameras():  # these are the test cameras
        if cam.pose_residual is not None:
            refined_poses[cam.image_name] = {
                'world_view_transform': cam.world_view_transform.detach().clone(),
                'camera_center': cam.camera_center.detach().clone(),
                'pose_residual': cam.pose_residual.detach().clone(),
            }
        else:
            refined_poses[cam.image_name] = {
                'world_view_transform': cam.base_world_view_transform.clone(),
                'camera_center': cam.camera_center.detach().clone(),
                'pose_residual': None,
            }
    torch.save(refined_poses, os.path.join(save_path, "refined_poses.pt"))
    print(f"[INFO] Saved refined poses to {os.path.join(save_path, 'refined_poses.pt')}")

    # Restore original camera lists
    scene.train_cameras[1.0] = original_train_cameras
    scene.test_cameras[1.0] = original_test_cameras

    print("[INFO] Test view pose alignment complete.")


def prepare_output_and_logger(dataset, args):    
    if not dataset.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        dataset.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(dataset.model_path))
    os.makedirs(dataset.model_path, exist_ok = True)
    with open(os.path.join(dataset.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(dataset))))

    # Create WandB run       
    global WANDB_FOUND
    WANDB_FOUND = (
        WANDB_FOUND
        and (args.wandb_project is not None)
        and (args.wandb_entity is not None)
    )
    if WANDB_FOUND:
        run = wandb.init(
            name=args.wandb_name,
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=args,
        )
    else:
        run=None
        print("[INFO] WandB not found, skipping logging.")
    return run


def resolve_rasterizer(rasterizer: str, multiview_rasterizer=None):
    """Return ``(render_fn, integrate_fn, multiview_render_fn)``.

    This is the single place that maps rasterizer names to callables, shared by
    the command line entry point and :func:`gaussian_wrapping.api.run_training`.
    """
    if rasterizer == "radegs":
        from gaussian_wrapping.gaussian_renderer.radegs import render_radegs as render_fn
        from gaussian_wrapping.gaussian_renderer.radegs import integrate_radegs as integrate_fn
    elif rasterizer == "ours":
        from gaussian_wrapping.gaussian_renderer.ours import render_ours as render_fn
        from gaussian_wrapping.gaussian_renderer.ours import integrate_ours as integrate_fn
    else:
        raise ValueError(f"Invalid rasterizer: {rasterizer}")

    if multiview_rasterizer == "ours":
        from gaussian_wrapping.gaussian_renderer.ours import render_ours as multiview_render_fn
    elif multiview_rasterizer is None:
        multiview_render_fn = None
    else:
        raise ValueError(f"Invalid multiview rasterizer: {multiview_rasterizer}")

    return render_fn, integrate_fn, multiview_render_fn


def load_regularization_configs(args):
    """Load the regularization YAML configs referenced by ``args``.

    Returns ``(depth_order_config, normal_field_config, multiview_config, milo_config)``.
    Disabled regularizers yield ``None``.
    """
    def _load(group, name):
        path = os.path.join(BASE_DIR, "configs", group, f"{name}.yaml")
        with open(path, "r") as f:
            return yaml.safe_load(f)

    depth_order_config = None
    if args.depth_order:
        depth_order_config = _load("depth_order", args.depth_order_config)
        print(f"[INFO] Using depth order regularization with config: {args.depth_order_config}")

    normal_field_config = None
    if args.use_normal_field:
        normal_field_config = _load("normal_field", args.normal_field_config)
        print(f"[INFO] Using normal field with config: {args.normal_field_config}")

    multiview_config = None
    if args.multiview:
        multiview_config = _load("multiview", args.multiview_config)
        print(f"[INFO] Using multiview regularization with config: {args.multiview_config}")

    milo_config = None
    if args.milo:
        milo_config = _load("mesh_in_the_loop", args.milo_config)
        print(f"[INFO] Using mesh-in-the-loop regularization with config: {args.milo_config}")

    return depth_order_config, normal_field_config, multiview_config, milo_config


def main(argv=None):
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # ----- Usual arguments -----
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=-1)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    
    # ----- Rasterization technique -----
    parser.add_argument("--rasterizer", type=str, default="radegs", choices=["radegs", "ours"])
    
    # ----- Normal Field -----
    parser.add_argument("--no_normal_field", action="store_true")
    parser.add_argument("--normal_field_config", type=str, default="default_regular_densification")
    # Gaussians management
    parser.add_argument("--dense_gaussians", action="store_true")
    parser.add_argument("--detach_gaussian_rendering", action="store_true")

    # ----- Densification and Simplification -----
    # > Inspired by Mini-Splatting2.
    # > Used for pruning, densification and Gaussian pivots selection.
    parser.add_argument("--N_max_gaussians", type=int, default=None,
        help="Cap Gaussian count during Normal Field Densification. If the next densification would exceed this, only the highest-error Gaussians are added up to the cap. None = no limit.")
    parser.add_argument("--warn_until_iter", type=int, default=3000)
    parser.add_argument("--non_maximal_pruning_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--use_max_size_threshold", action=BooleanOptionalAction, default=False)
    
    # ----- Depth-Normal consistency Regularization -----
    # > Inspired by 2DGS, GOF, RaDe-GS...
    parser.add_argument("--regularization_from_iter", type=int, default = 7_000)
    parser.add_argument("--lambda_depth_normal", type=float, default = 0.05)
    parser.add_argument("--mask_depth_normal", action="store_true")
    parser.add_argument("--mask-opacity-loss", action=BooleanOptionalAction, default=False,
        dest="use_mask_opacity_loss",
        help="Encourage zero rendered opacity in masked-out regions.")
    parser.add_argument("--mask-opacity-lambda", type=float, default=1.0,
        help="Weight for the mask opacity loss.")

    # ----- Multiview Regularization -----
    parser.add_argument("--multiview", action=BooleanOptionalAction, default=True)
    parser.add_argument("--multiview_config", type=str, default="fast")
    parser.add_argument("--multiview_rasterizer", type=str, default=None)
    parser.add_argument("--multiview_factor", type=float, default=1.0)
    
    # ----- Mesh-In-the-Loop Regularization -----
    parser.add_argument("--milo", action="store_true")
    parser.add_argument("--milo_config", type=str, default="default_regular_densification")
    
    # ----- Depth Order Regularization (Learned Prior) -----
    # > This loss relies on Depth-AnythingV2, and is not used in MILo paper.
    # > In the paper, MILo does not rely on any learned prior. 
    parser.add_argument("--depth_order", action="store_true")
    parser.add_argument("--depth_order_config", type=str, default="default")

    # ----- 3D Mip Filter -----
    # > Inspired by Mip-Splatting.
    parser.add_argument("--disable_mip_filter", action="store_true", default=False)
    parser.add_argument("--update_mip_filter_every", type=int, default=100)

    # ----- Appearance Network for Exposure-aware loss -----
    # > Inspired by GOF.
    parser.add_argument("--decoupled_appearance", action="store_true")
    # > Inspired by PGSR.
    parser.add_argument("--exposure_compensation", action=BooleanOptionalAction, default=True)
    
    # ----- PGSR losses -----
    parser.add_argument("--use_scale_loss", action="store_true")
    parser.add_argument("--scale_loss_weight", type=float, default=100.0)
    parser.add_argument("--weight_by_img_grad", action="store_true")

    # ----- Logging -----
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_name", type=str, default=None)
    
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    args.save_iterations.append(args.iterations)
    if not -1 in args.test_iterations:
        args.test_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    args.use_normal_field = not args.no_normal_field
    
    if args.port == -1:
        args.port = np.random.randint(5000, 9000)
        print(f"Using random port: {args.port}")
        
    depth_order_config, normal_field_config, multiview_config, milo_config = \
        load_regularization_configs(args)
    
    # Message for detach_gaussian_rendering
    if args.detach_gaussian_rendering:
        print(f"[INFO] Detaching Gaussian rendering for mesh regularization.")
    
    # Import rendering function
    print(f"[INFO] Using {args.rasterizer} as rasterizer.")
    render_fn, _integrate_fn, multiview_render_fn = resolve_rasterizer(
        args.rasterizer, args.multiview_rasterizer
    )
    args.use_abs_grad_for_densification = True
    if args.rasterizer == "ours":
        args.mask_depth_normal = True
        print(f"[INFO] Using Ours rasterizer. Setting mask_depth_normal to True.")
        
    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    torch.cuda.synchronize()
    time_start=time.time()
    
    training(
        lp.extract(args), op.extract(args), pp.extract(args), 
        args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args,
        depth_order_config,
        normal_field_config,
        multiview_config,
        milo_config,
        args.log_interval,
        render_fn=render_fn,
        multiview_render_fn=multiview_render_fn,
        enable_gui=True,
    )

    torch.cuda.synchronize()
    time_end=time.time()
    time_total=time_end-time_start
    print('Training time: %fs'%(time_total))

    time_txt_path=os.path.join(args.model_path, r'time.txt')
    with open(time_txt_path, 'w') as f:  
        f.write(str(time_total)) 

    # All done
    print("\nTraining complete.")


if __name__ == "__main__":
    main()