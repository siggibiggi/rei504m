import re
import json
import numpy as np
import os
import argparse

def parse_xyz(s):
    v = dict(re.findall(r"([XYZ])=(\S+)", s))
    return [float(v["X"]), float(v["Y"]), float(v["Z"])]

def resample_circles(circles_data, ground_level, expected_dbh, tree_id, num_circles=64, max_height=None):
    centers = np.array([parse_xyz(c['Centre']) for c in circles_data])
    normals = np.array([parse_xyz(c['Normal']) for c in circles_data])
    radii = np.array([c['Radius'] for c in circles_data])
    
    valid_idx = centers[:, 1] >= ground_level
    if max_height is not None:
        valid_idx = valid_idx & (centers[:, 1] <= max_height)
        
    centers = centers[valid_idx]

    if len(centers) == 0:
        raise ValueError(f"Tree {tree_id} has no circles at/above ground level ({ground_level}) within max height.")
        
    normals = normals[valid_idx]
    radii = radii[valid_idx]

    _, unique_idx = np.unique(centers[:, 1], return_index=True)
    unique_idx = np.sort(unique_idx)

    centers = centers[unique_idx]
    normals = normals[unique_idx]
    radii = radii[unique_idx]

    if len(centers) < 2:
        return np.tile(np.hstack([centers[0], normals[0], radii[0]]), (num_circles, 1))
    
    diffs = np.diff(centers, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cum_dists = np.insert(np.cumsum(dists), 0, 0)
    
    target_dists = np.linspace(0, cum_dists[-1], num_circles)
    
    resampled_centers = np.zeros((num_circles, 3))
    resampled_normals = np.zeros((num_circles, 3))
    
    for i in range(3):
        resampled_centers[:, i] = np.interp(target_dists, cum_dists, centers[:, i])
        resampled_normals[:, i] = np.interp(target_dists, cum_dists, normals[:, i])
        
    resampled_radii = np.interp(target_dists, cum_dists, radii)
    
    norms = np.linalg.norm(resampled_normals, axis=1, keepdims=True)
    resampled_normals = resampled_normals / norms
    
    circles_64 = np.column_stack((resampled_centers, resampled_normals, resampled_radii))
    
    closest_idx = np.argmin(np.abs(circles_64[:, 1]))
    resampled_dbh = circles_64[closest_idx, 6] * 2
    error_mm = abs(resampled_dbh - expected_dbh) * 1000
    
    if error_mm > 1.1:
        print(f"WARNING: {tree_id} DBH error {error_mm:.2f}mm exceeds 1.1mm tolerance!")
        
    return circles_64

def process_dataset(json_path, output_npz_path, max_height=None):
    print("Loading Trees.json...")
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    trees = data['Elements']
    
    tree_ids, species, dbhs, ground_levels = [], [], [], []
    all_circles, all_poses, all_image_paths = [], [], []
    
    for i, tree in enumerate(trees):
        tree_id = f"tree_{i}"

        if tree_id == "tree_8":
            continue
        
        tree_ids.append(tree_id)
        species.append(tree['Species'])
        dbhs.append(tree['DBH'])
        ground_levels.append(tree['GroundLevel'])
        
        circles_64 = resample_circles(tree['Circles'], tree['GroundLevel'], tree['DBH'], tree_id, num_circles=64, max_height=max_height)
        all_circles.append(circles_64)
        
        tree_poses = []
        tree_img_paths = []
        for j, view in enumerate(tree["Views"]):
            img_path = f"images/{tree_id}_view_{j}.png"
            tree_img_paths.append(img_path)

            loc = parse_xyz(view["CameraLocation"])
            pose = [
                loc[0], loc[1], loc[2],
                view["RotationQuaternionW"], view["RotationQuaternionX"],
                view["RotationQuaternionY"], view["RotationQuaternionZ"],
            ]
            tree_poses.append(pose)
            
        all_poses.append(tree_poses)
        all_image_paths.append(tree_img_paths)
        
    print(f"Saving processed data to {output_npz_path}...")
    np.savez(
        output_npz_path,
        tree_id=np.array(tree_ids, dtype=str),
        species=np.array(species, dtype=str),
        dbh=np.array(dbhs, dtype=np.float32),
        ground_level=np.array(ground_levels, dtype=np.float32),
        circles=np.array(all_circles, dtype=np.float32),
        poses=np.array(all_poses, dtype=np.float32),
        image_paths=np.array(all_image_paths, dtype=str)
    )
    print("Done! Data contract fulfilled.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse Orb dataset to NPZ.")
    parser.add_argument("--trees", type=str, default="raw/Trees.json", help="Path to input Trees.json")
    parser.add_argument("--out", type=str, default="processed/sample_v1.npz", help="Path for output .npz")
    parser.add_argument("--max-height", type=float, default=None, help="Maximum height to clip the circles")
    
    args = parser.parse_args()
    process_dataset(args.trees, args.out, max_height=args.max_height)
