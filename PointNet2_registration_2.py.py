"""PointNet++ 全局相似度、PCA 初始位姿与局部描述子配准。"""
import torch
import torch.nn as nn
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from pathlib import Path
import time
import copy
import os
from sklearn.neighbors import NearestNeighbors
from pointnet2_registration import (
    ransac_with_deep_matches, visualize_registration_comparison,
    evaluate_registration_comprehensive as evaluate_base, print_registration_table,
)
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
print("✅ 已设置中文字体支持")

# 导入现有的PointNet++模块
try:
    from pointnet2_model import PointNet2Cls
    from pointnet2_utils import PointNetSetAbstraction
    print("✅ 成功导入现有PointNet++模块")
except ImportError:
    # 备用：内联定义
    print("⚠️  无法导入模块，使用内联定义")
    # ... [这里可以粘贴你的完整PointNet++代码] ...

# ==================== 1. 加载模型函数 ====================
def load_pointnet2_model(model_path=None, num_classes=40, device='cpu'):
    """加载PointNet++模型"""
    print("🔧 加载PointNet++模型...")
    
    # 创建模型
    model = PointNet2Cls(num_class=num_classes, normal_channel=False)
    
    if not model_path or not Path(model_path).exists():
        print("  ⚠️  未找到预训练权重，使用随机初始化")
        model.to(device)
        model.eval()
        return model
    
    print(f"  加载预训练权重: {model_path}")
    
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k[7:]: v for k, v in state_dict.items()}
        
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(f"  ✅ 权重加载成功")
        
        if missing_keys:
            print(f"  ⚠️  缺失的键: {len(missing_keys)}个")
        if unexpected_keys:
            print(f"  ⚠️  意外的键: {len(unexpected_keys)}个")
            
    except Exception as e:
        print(f"  ❌ 权重加载失败: {e}")
        print("  使用随机初始化权重")
    
    model.to(device)
    model.eval()
    return model

# ==================== 2. 点云处理函数 ====================
def load_point_clouds():
    """加载点云文件"""
    print("搜索点云文件...")
    
    ply_files = list(Path("./data").glob("*.ply"))
    if not ply_files:
        print("❌ 未找到点云文件，使用测试数据")
        return create_test_data()
    
    print(f"找到 {len(ply_files)} 个点云文件:")
    for i, file in enumerate(ply_files, 1):
        print(f"  [{i}] {file.name}")
    
    try:
        idx1 = int(input("输入第一个文件编号: ")) - 1
        idx2 = int(input("输入第二个文件编号: ")) - 1
        
        if idx1 < 0 or idx2 < 0 or idx1 >= len(ply_files) or idx2 >= len(ply_files) or idx1 == idx2:
            print("❌ 编号无效，使用前两个文件")
            idx1, idx2 = 0, 1
    except:
        print("❌ 输入错误，使用前两个文件")
        idx1, idx2 = 0, 1
    
    file1 = ply_files[idx1]
    file2 = ply_files[idx2]
    
    print(f"\n加载: {file1.name} 和 {file2.name}")
    
    source = o3d.io.read_point_cloud(str(file1))
    target = o3d.io.read_point_cloud(str(file2))
    
    if len(source.points) == 0 or len(target.points) == 0:
        print("❌ 加载失败，创建测试数据")
        return create_test_data()
    
    print(f"源点云点数: {len(source.points):,}")
    print(f"目标点云点数: {len(target.points):,}")
    
    return source, target, file1.name, file2.name

def create_test_data():
    """创建测试数据"""
    print("创建测试点云...")
    
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0)
    mesh = mesh.subdivide_midpoint(number_of_iterations=2)
    mesh.compute_vertex_normals()
    
    source = mesh.sample_points_poisson_disk(number_of_points=5000)
    
    angle = np.radians(45)
    R = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    t = np.array([0.2, 0.1, 0.05])
    
    transformation = np.eye(4)
    transformation[:3, :3] = R
    transformation[:3, 3] = t
    
    target = copy.deepcopy(source)
    target.transform(transformation)
    
    points = np.asarray(target.points)
    noise = np.random.normal(0, 0.005, points.shape)
    target.points = o3d.utility.Vector3dVector(points + noise)
    
    source.estimate_normals()
    target.estimate_normals()
    
    return source, target, "test_source", "test_target"

def prepare_pointcloud_for_pointnet(points, num_points=1024, device='cpu'):
    """准备点云数据给PointNet++"""
    if len(points) > num_points:
        indices = np.random.choice(len(points), num_points, replace=False)
        points = points[indices]
    elif len(points) < num_points:
        repeat_times = num_points // len(points) + 1
        points = np.tile(points, (repeat_times, 1))[:num_points]
    
    points_tensor = torch.from_numpy(points.T).float().unsqueeze(0)
    return points_tensor.to(device)

# ==================== 3. 工具函数 ====================
def compute_rigid_transform(src, tgt):
    """计算刚体变换"""
    src_centroid = np.mean(src, axis=0)
    tgt_centroid = np.mean(tgt, axis=0)
    
    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid
    
    H = np.dot(src_centered.T, tgt_centered)
    
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None, None
    
    R = np.dot(Vt.T, U.T)
    
    # 确保是右手系
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)
    
    t = tgt_centroid - np.dot(R, src_centroid)
    
    return R, t

def compute_pca(points):
    """计算点云的主成分分析"""
    if len(points) < 3:
        return np.eye(3)
    
    # 去中心化
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    
    # 计算协方差矩阵
    cov_matrix = np.cov(points_centered, rowvar=False)
    
    # 特征值分解
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 按特征值降序排序
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]
        
        # 确保是右手坐标系
        if np.linalg.det(eigenvectors) < 0:
            eigenvectors[:, 0] *= -1
        
        return eigenvectors
    except:
        return np.eye(3)

def rotation_matrix_from_euler(angles):
    """从欧拉角创建旋转矩阵"""
    rx, ry, rz = angles
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])
    
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])
    
    return np.dot(Rz, np.dot(Ry, Rx))

def apply_transform_to_points(points, transform):
    """将变换应用到点云"""
    R = transform[:3, :3]
    t = transform[:3, 3]
    return np.dot(points, R.T) + t

def icp_refinement(source, target, initial_transform, voxel_size):
    """ICP精配准 - 使用Point-to-Point"""
    distance_threshold = voxel_size * 1.5
    
    reg_result = o3d.pipelines.registration.registration_icp(
        source, target, distance_threshold, initial_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=100,
            relative_fitness=1e-6,
            relative_rmse=1e-6
        )
    )
    
    print(f"  ICP适应度: {reg_result.fitness:.4f}")
    print(f"  ICP RMSE: {reg_result.inlier_rmse:.6f}")
    
    return reg_result.transformation

# ==================== 4. 全局特征辅助的配准流程 ====================
def estimate_transform_from_global_features(source_global, target_global, source_points, target_points):
    """从全局特征估算初始变换"""
    try:
        # 对点云进行PCA
        source_pca = compute_pca(source_points)
        target_pca = compute_pca(target_points)
        
        # 主轴符号不唯一。比较四种保持右手系的旋转和单位旋转。
        tree = NearestNeighbors(n_neighbors=1).fit(target_points)
        rotations = [target_pca @ np.diag(signs) @ source_pca.T
                     for signs in [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)]]
        best = np.inf
        transform = np.eye(4)
        for R in rotations + [np.eye(3)]:
            t = target_points.mean(0) - R @ source_points.mean(0)
            distances = tree.kneighbors(source_points @ R.T + t)[0]
            score = np.median(distances)
            if score < best:
                best = score
                transform[:3, :3] = R
                transform[:3, 3] = t
        return transform
    except np.linalg.LinAlgError:
        return np.eye(4)


def match_deep_features_improved(source_points, target_points, source_features,
                                 target_features, global_similarity, k=3):
    if len(source_points) != len(source_features) or len(target_points) != len(target_features):
        raise ValueError("Each descriptor must have one matching FPS center")
    def normalize(features):
        return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    similarity = normalize(source_features) @ normalize(target_features).T
    threshold, count = ((0.6, k) if global_similarity > 0.6 else
                        (0.5, k+1) if global_similarity > 0.3 else (0.4, k+2))
    forward = np.argsort(similarity, axis=1)[:, -count:]
    reverse = np.argsort(similarity, axis=0)[-count:]
    matches = [(i, j, similarity[i,j]) for i, row in enumerate(forward) for j in row
               if similarity[i,j] > threshold and i in reverse[:, j]]
    return np.asarray(matches).reshape(-1, 3)


def ransac_with_deep_matches_and_initial(source_points, target_points, matches,
                                         initial_transform, num_iterations=1000, threshold=0.05):
    if len(matches) < 3:
        return initial_transform
    a = source_points[matches[:, 0].astype(int)]
    b = target_points[matches[:, 1].astype(int)]
    def support(matrix):
        return np.count_nonzero(np.linalg.norm(apply_transform_to_points(a, matrix)-b, axis=1) < threshold)
    best = initial_transform
    best_count = support(best)
    for _ in range(num_iterations):
        candidate = np.eye(4)
        if np.random.random() < 0.3:
            delta = rotation_matrix_from_euler(np.random.uniform(-0.1, 0.1, 3))
            candidate[:3,:3] = delta @ initial_transform[:3,:3]
            candidate[:3,3] = initial_transform[:3,3] + np.random.uniform(-0.01, 0.01, 3)
        else:
            ids = np.random.choice(len(matches), 3, replace=False)
            r, t = compute_rigid_transform(a[ids], b[ids])
            if r is None:
                continue
            candidate[:3,:3], candidate[:3,3] = r, t
        count = support(candidate)
        if count > best_count:
            best, best_count = candidate, count
    print(f"RANSAC内点: {best_count}/{len(matches)}")
    return best


def pointnet_feature_registration_improved(source, target, model, voxel_size=0.05, device='cpu',
                                            diagnostics=None):
    a, b = [np.asarray(p.voxel_down_sample(voxel_size).points).copy() for p in (source,target)]
    sa, sb = [prepare_pointcloud_for_pointnet(p, 1024, device) for p in (a,b)]
    with torch.no_grad():
        ga, gb = [model.extract_descriptor(t).cpu().numpy().ravel() for t in (sa,sb)]
    similarity = float(ga @ gb / (np.linalg.norm(ga)*np.linalg.norm(gb)+1e-8))
    initial = np.eye(4)
    if similarity > 0.3:
        initial = estimate_transform_from_global_features(ga, gb, a, b)
        sa = prepare_pointcloud_for_pointnet(apply_transform_to_points(a, initial), 1024, device)
    x, fx = model.local_keypoints(sa)
    y, fy = model.local_keypoints(sb)
    matches = match_deep_features_improved(x, y, fx.T, fy.T, similarity, k=5)
    if similarity > 0.3:
        residual = ransac_with_deep_matches_and_initial(x, y, matches, np.eye(4), 1000, 2*voxel_size)
    else:
        residual = ransac_with_deep_matches(x, y, matches, 2000, 2*voxel_size)
    # x already contains the pre-aligned centers. Apply PCA exactly once.
    pose = icp_refinement(source, target, residual @ initial, voxel_size)
    if diagnostics is not None:
        diagnostics.update(ga=ga, gb=gb, initial=initial, dim=fx.shape[0])
    return pose, similarity, len(matches)


def visualize_global_feature_analysis(source, target, source_down, target_down, source_global,
                                      target_global, global_similarity, initial_transform, voxel_size):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    a, b = np.asarray(source_down.points), np.asarray(target_down.points)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, points, title in zip(axes[0], (a, apply_transform_to_points(a, initial_transform)),
                                 ("Input", "Initial pose")):
        ax.scatter(*points[:, :2].T, s=2, label="Source")
        ax.scatter(*b[:, :2].T, s=2, label="Target")
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.legend()
    axes[1,0].plot(source_global, label="Source")
    axes[1,0].plot(target_global, alpha=.7, label="Target")
    axes[1,0].legend()
    axes[1,0].set_title(f"Cosine similarity {global_similarity:.3f}")
    axes[1,1].scatter(source_global, target_global, s=5)
    axes[1,1].set(xlabel="Source descriptor", ylabel="Target descriptor")
    fig.tight_layout()
    fig.savefig(f"results/figures/global_feature_analysis_{stamp}.png", dpi=150)
    plt.show()
    plt.close(fig)
    return stamp


def evaluate_registration_comprehensive(source, target, transformation, voxel_size, feature_dim=None,
                                       num_matches=None, global_similarity=None, total_time=None):
    result = evaluate_base(source, target, transformation, voxel_size, feature_dim, num_matches)
    result.update(inlier_count=int(np.sum(result["distances"] < 2*voxel_size)),
                  global_similarity=global_similarity, total_time=total_time)
    return result


def main_improved():
    os.makedirs("results/figures", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_pointnet2_model("./best_model.pth", 40, device)
    source, target, source_name, target_name = load_point_clouds()
    choice = input("体素大小 [1] 0.005  [2] 0.05  [3] 0.1: ").strip()
    voxel_size = {"1": 0.005, "2": 0.05, "3": 0.1}.get(choice, 0.005)
    details = {}
    start_time = time.time()
    final_transform, global_similarity, matches_count = pointnet_feature_registration_improved(
        source, target, model, voxel_size, device, diagnostics=details)
    elapsed_time = time.time() - start_time
    source_down, target_down = [p.voxel_down_sample(voxel_size) for p in (source, target)]
    source_global, target_global = details["ga"], details["gb"]
    initial_transform, source_feat_dim = details["initial"], details["dim"]

    # 可视化全局特征分析
    timestamp = visualize_global_feature_analysis(
        source, target, source_down, target_down,
        source_global, target_global, global_similarity,
        initial_transform, voxel_size
    )
    
    # 综合评估
    evaluation = evaluate_registration_comprehensive(
        source, target, final_transform, voxel_size,
        feature_dim=source_feat_dim,
        num_matches=matches_count,
        global_similarity=global_similarity,
        total_time=elapsed_time
    )
    
    # 保存结果
    output_dir = f"results/pointnet_registration_improved_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存点云文件
    source_transformed = copy.deepcopy(source)
    source_transformed.transform(final_transform)
    
    o3d.io.write_point_cloud(f"{output_dir}/source_original.ply", source)
    o3d.io.write_point_cloud(f"{output_dir}/target_original.ply", target)
    o3d.io.write_point_cloud(f"{output_dir}/source_registered.ply", source_transformed)
    
    # 保存详细结果报告
    with open(f"{output_dir}/registration_report_improved.txt", "w", encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("PointNet++ 改进版配准结果报告\n")
        f.write("="*60 + "\n\n")
        
        f.write("📁 文件信息:\n")
        f.write("-"*50 + "\n")
        f.write(f"源点云: {source_name}\n")
        f.write(f"目标点云: {target_name}\n")
        f.write(f"体素大小: {voxel_size:.3f}\n")
        f.write(f"全局特征相似度: {global_similarity:.3f}\n")
        f.write(f"处理时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总耗时: {elapsed_time:.2f}秒\n\n")
        
        f.write("📈 配准结果:\n")
        f.write("-"*50 + "\n")
        f.write(f"内点比率:       {evaluation['inlier_ratio']:.3%}\n")
        f.write(f"平均距离:       {evaluation['mean_distance']:.6f}\n")
        f.write(f"中位数距离:     {evaluation['median_distance']:.6f}\n")
        f.write(f"特征维度:       {source_feat_dim}\n")
        f.write(f"特征匹配对数:   {matches_count:,}\n")
        f.write(f"内点数量:       {evaluation['inlier_count']:,}\n\n")
        
        f.write("⚡ 性能统计:\n")
        f.write("-"*50 + "\n")
        f.write(f"全局特征相似度: {global_similarity:.3f}\n")
        f.write(f"相似度评估: ")
        if global_similarity < 0.2:
            f.write("低 (可能是不同物体)\n")
        elif global_similarity < 0.4:
            f.write("中 (可能存在大角度旋转)\n")
        else:
            f.write("高 (预计配准效果良好)\n")
        f.write(f"内点比率:       {evaluation['inlier_ratio']:.3%}\n")
        f.write(f"内点比率评估: ")
        if evaluation['inlier_ratio'] < 0.3:
            f.write("差\n")
        elif evaluation['inlier_ratio'] < 0.6:
            f.write("一般\n")
        else:
            f.write("好\n")
        f.write("\n")
        
        f.write("🔢 变换矩阵 (4x4):\n")
        f.write("-"*50 + "\n")
        for i, row in enumerate(final_transform):
            f.write(f"[{row[0]:>10.6f} {row[1]:>10.6f} {row[2]:>10.6f} {row[3]:>10.6f}]\n")
        
        f.write(f"\n📁 生成文件:\n")
        f.write(f"-"*50 + "\n")
        f.write(f"1. {output_dir}/source_original.ply (原始源点云)\n")
        f.write(f"2. {output_dir}/target_original.ply (目标点云)\n")
        f.write(f"3. {output_dir}/source_registered.ply (配准后点云)\n")
        f.write(f"4. {output_dir}/registration_report_improved.txt (本报告)\n")
        f.write(f"5. results/figures/global_feature_analysis_{timestamp}.png (全局特征分析图)\n")
    
    print(f"\n💾 结果已保存到目录: {output_dir}")
    
    # 可视化最终结果
    visualize_registration_comparison(
        source, target, source_transformed,
        "PointNet++ 改进版配准结果"
    )
    
    # 最终评估
    print("\n" + "="*60)
    print("🎯 最终配准评估")
    print("="*60)
    
    if evaluation['inlier_ratio'] > 0.7 and global_similarity > 0.5:
        print("✅ 配准非常成功！")
        print("   - 内点比率高")
        print("   - 全局特征相似度高")
        print("   - 点云对齐良好")
    elif evaluation['inlier_ratio'] > 0.4 and global_similarity > 0.3:
        print("⚠️  配准效果一般")
        print("   - 内点比率中等")
        print("   - 可能存在一些对齐误差")
    else:
        print("❌ 配准效果较差")
        print("   - 内点比率低")
        print("   - 可能需要调整参数或检查点云质量")
    
    print("\n" + "="*60)
    print("✅ PointNet++ 改进版特征配准完成!")
    print("="*60)
    print(f"📊 关键结果:")
    print(f"  - 全局特征相似度: {global_similarity:.3f}")
    print(f"  - 内点比率: {evaluation['inlier_ratio']:.3%}")
    print(f"  - 平均距离: {evaluation['mean_distance']:.6f}")
    print(f"  - 中位数距离: {evaluation['median_distance']:.6f}")
    print(f"  - 特征维度: {source_feat_dim}")
    print(f"  - 特征匹配对数: {matches_count:,}")
    print(f"  - 总处理时间: {elapsed_time:.2f}秒")
    print(f"  - 结果保存到: {output_dir}")
    print("="*60)

# ==================== 7. 原始版本（兼容性） ====================
def pointnet_feature_registration_original(source, target, model, voxel_size=0.05, device='cpu'):
    """原始版本PointNet++特征配准（用于对比）"""
    print("\n" + "="*60)
    print("原始版本PointNet++特征配准")
    print("="*60)
    
    start_time = time.time()
    
    # 下采样
    source_down = source.voxel_down_sample(voxel_size)
    target_down = target.voxel_down_sample(voxel_size)
    
    # 提取特征
    source_points = np.asarray(source_down.points)
    target_points = np.asarray(target_down.points)
    
    source_tensor = prepare_pointcloud_for_pointnet(source_points, 1024, device)
    target_tensor = prepare_pointcloud_for_pointnet(target_points, 1024, device)
    
    with torch.no_grad():
        source_points, source_l1_feat = model.local_keypoints(source_tensor)
        target_points, target_l1_feat = model.local_keypoints(target_tensor)

    # 特征匹配
    matches = []
    n_source = min(len(source_points), len(source_l1_feat.T))
    n_target = min(len(target_points), len(target_l1_feat.T))
    
    if n_source > 0 and n_target > 0:
        source_features = source_l1_feat.T[:n_source]
        target_features = target_l1_feat.T[:n_target]
        
        source_norm = source_features / (np.linalg.norm(source_features, axis=1, keepdims=True) + 1e-8)
        target_norm = target_features / (np.linalg.norm(target_features, axis=1, keepdims=True) + 1e-8)
        
        similarity = np.dot(source_norm, target_norm.T)
        
        for i in range(n_source):
            target_indices = np.argsort(similarity[i])[-3:][::-1]
            for j in target_indices:
                if j < n_target:
                    score = similarity[i, j]
                    if score > 0.5:
                        matches.append([i, j, score])
    
    matches = np.array(matches) if matches else np.array([])
    
    # RANSAC
    if len(matches) >= 3:
        best_inliers = 0
        best_transform = np.eye(4)
        
        for _ in range(1000):
            sample_idx = np.random.choice(len(matches), 3, replace=False)
            sample = matches[sample_idx]
            
            src_pts = source_points[sample[:, 0].astype(int)]
            tgt_pts = target_points[sample[:, 1].astype(int)]
            
            R, t = compute_rigid_transform(src_pts, tgt_pts)
            
            if R is not None:
                transformed_src = np.dot(source_points[matches[:, 0].astype(int)], R.T) + t
                distances = np.linalg.norm(transformed_src - target_points[matches[:, 1].astype(int)], axis=1)
                inliers = np.sum(distances < voxel_size*2)
                
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_transform = np.eye(4)
                    best_transform[:3, :3] = R
                    best_transform[:3, 3] = t
        
        initial_transform = best_transform
    else:
        initial_transform = np.eye(4)
    
    # ICP
    final_transform = icp_refinement(source, target, initial_transform, voxel_size)
    
    elapsed_time = time.time() - start_time
    print(f"\n⏱️  总耗时: {elapsed_time:.2f}秒")
    
    return final_transform

# ==================== 8. 程序入口 ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("PointNet++ 点云配准系统")
    print("="*60)
    
    print("     - 使用全局特征辅助")
    print("     - 优化大角度旋转配准")
    print("     - 包含详细分析和可视化")
    
    main_improved()
