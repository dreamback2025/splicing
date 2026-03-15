import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage import exposure
import os


def detect_stitching_errors(img1_path, img2_path, stitched_path):
    # 读取图像
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    stitched = cv2.imread(stitched_path)

    if img1 is None or img2 is None or stitched is None:
        raise ValueError("无法读取图像文件，请检查路径是否正确")

    # 转换为灰度图用于特征检测
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    gray_stitched = cv2.cvtColor(stitched, cv2.COLOR_BGR2GRAY)

    # 初始化SIFT检测器
    sift = cv2.SIFT_create()

    # 检测关键点和描述符
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    kp_stitched, des_stitched = sift.detectAndCompute(gray_stitched, None)

    # 分别匹配stitched与img1和img2
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # 匹配stitched与img1
    matches1 = flann.knnMatch(des_stitched, des1, k=2)
    good_matches1 = []
    for m, n in matches1:
        if m.distance < 0.7 * n.distance:
            good_matches1.append(m)

    # 匹配stitched与img2
    matches2 = flann.knnMatch(des_stitched, des2, k=2)
    good_matches2 = []
    for m, n in matches2:
        if m.distance < 0.7 * n.distance:
            good_matches2.append(m)

    # 获取匹配点坐标
    src_pts1 = np.float32([kp_stitched[m.queryIdx].pt for m in good_matches1]).reshape(-1, 1, 2)
    dst_pts1 = np.float32([kp1[m.trainIdx].pt for m in good_matches1]).reshape(-1, 1, 2)

    src_pts2 = np.float32([kp_stitched[m.queryIdx].pt for m in good_matches2]).reshape(-1, 1, 2)
    dst_pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches2]).reshape(-1, 1, 2)

    # 使用RANSAC计算单应性矩阵
    H1, mask1 = cv2.findHomography(src_pts1, dst_pts1, cv2.RANSAC, 5.0)
    H2, mask2 = cv2.findHomography(src_pts2, dst_pts2, cv2.RANSAC, 5.0)

    # 获取内点
    inliers_mask1 = mask1.ravel().tolist()
    inlier_count1 = sum(inliers_mask1)
    total_matches1 = len(good_matches1)

    inliers_mask2 = mask2.ravel().tolist()
    inlier_count2 = sum(inliers_mask2)
    total_matches2 = len(good_matches2)

    # 可视化匹配结果
    draw_params1 = dict(matchColor=(0, 255, 0),
                        singlePointColor=None,
                        matchesMask=inliers_mask1,
                        flags=2)

    draw_params2 = dict(matchColor=(0, 255, 0),
                        singlePointColor=None,
                        matchesMask=inliers_mask2,
                        flags=2)

    matched_img1 = cv2.drawMatches(stitched, kp_stitched, img1, kp1, good_matches1, None, **draw_params1)
    matched_img2 = cv2.drawMatches(stitched, kp_stitched, img2, kp2, good_matches2, None, **draw_params2)

    # 计算重投影误差
    reproj_errors1 = []
    for i, m in enumerate(good_matches1):
        if inliers_mask1[i]:
            src_pt = np.array([kp_stitched[m.queryIdx].pt[0], kp_stitched[m.queryIdx].pt[1], 1])
            dst_pt = np.array([kp1[m.trainIdx].pt[0], kp1[m.trainIdx].pt[1]])

            # 投影变换
            projected_pt = H1.dot(src_pt)
            projected_pt = (projected_pt / projected_pt[2])[:2]

            # 计算欧氏距离
            error = np.linalg.norm(projected_pt - dst_pt)
            reproj_errors1.append(error)

    reproj_errors2 = []
    for i, m in enumerate(good_matches2):
        if inliers_mask2[i]:
            src_pt = np.array([kp_stitched[m.queryIdx].pt[0], kp_stitched[m.queryIdx].pt[1], 1])
            dst_pt = np.array([kp2[m.trainIdx].pt[0], kp2[m.trainIdx].pt[1]])

            # 投影变换
            projected_pt = H2.dot(src_pt)
            projected_pt = (projected_pt / projected_pt[2])[:2]

            # 计算欧氏距离
            error = np.linalg.norm(projected_pt - dst_pt)
            reproj_errors2.append(error)

    mean_error1 = np.mean(reproj_errors1) if reproj_errors1 else 0
    max_error1 = np.max(reproj_errors1) if reproj_errors1 else 0

    mean_error2 = np.mean(reproj_errors2) if reproj_errors2 else 0
    max_error2 = np.max(reproj_errors2) if reproj_errors2 else 0

    # 投影变换验证
    height1, width1 = img1.shape[:2]
    height2, width2 = img2.shape[:2]

    warped_stitched_to_img1 = cv2.warpPerspective(stitched, H1, (width1, height1))
    warped_stitched_to_img2 = cv2.warpPerspective(stitched, H2, (width2, height2))

    # 差异分析
    diff_img1 = cv2.absdiff(img1, warped_stitched_to_img1)
    diff_img2 = cv2.absdiff(img2, warped_stitched_to_img2)

    # 计算SSIM结构相似性
    ssim_score1, ssim_diff1 = ssim(
        cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(warped_stitched_to_img1, cv2.COLOR_BGR2GRAY),
        full=True
    )
    ssim_diff1 = (ssim_diff1 * 255).astype("uint8")

    ssim_score2, ssim_diff2 = ssim(
        cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(warped_stitched_to_img2, cv2.COLOR_BGR2GRAY),
        full=True
    )
    ssim_diff2 = (ssim_diff2 * 255).astype("uint8")

    # 可视化结果
    plt.figure(figsize=(20, 15))

    # 1. 特征匹配结果 (stitched vs img1)
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(matched_img1, cv2.COLOR_BGR2RGB))
    plt.title(
        f"Stitched与Image1匹配 (内点: {inlier_count1}/{total_matches1} = {inlier_count1 / total_matches1 * 100:.1f}%)")
    plt.axis('off')

    # 2. 特征匹配结果 (stitched vs img2)
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(matched_img2, cv2.COLOR_BGR2RGB))
    plt.title(
        f"Stitched与Image2匹配 (内点: {inlier_count2}/{total_matches2} = {inlier_count2 / total_matches2 * 100:.1f}%)")
    plt.axis('off')

    # 3. Image1与投影后的Stitched对比
    plt.subplot(3, 4, 3)
    blend1 = cv2.addWeighted(img1, 0.5, warped_stitched_to_img1, 0.5, 0)
    plt.imshow(cv2.cvtColor(blend1, cv2.COLOR_BGR2RGB))
    plt.title("Image1与投影后的Stitched融合")
    plt.axis('off')

    # 4. Image2与投影后的Stitched对比
    plt.subplot(3, 4, 4)
    blend2 = cv2.addWeighted(img2, 0.5, warped_stitched_to_img2, 0.5, 0)
    plt.imshow(cv2.cvtColor(blend2, cv2.COLOR_BGR2RGB))
    plt.title("Image2与投影后的Stitched融合")
    plt.axis('off')

    # 5. Image1差异图
    plt.subplot(3, 4, 5)
    plt.imshow(cv2.cvtColor(diff_img1, cv2.COLOR_BGR2RGB))
    plt.title(f"Image1差异 (平均误差: {np.mean(diff_img1):.1f})")
    plt.axis('off')

    # 6. Image2差异图
    plt.subplot(3, 4, 6)
    plt.imshow(cv2.cvtColor(diff_img2, cv2.COLOR_BGR2RGB))
    plt.title(f"Image2差异 (平均误差: {np.mean(diff_img2):.1f})")
    plt.axis('off')

    # 7. Image1 SSIM差异图
    plt.subplot(3, 4, 7)
    plt.imshow(ssim_diff1, cmap='jet')
    plt.title(f"Image1 SSIM图 (SSIM: {ssim_score1:.3f})")
    plt.colorbar()
    plt.axis('off')

    # 8. Image2 SSIM差异图
    plt.subplot(3, 4, 8)
    plt.imshow(ssim_diff2, cmap='jet')
    plt.title(f"Image2 SSIM图 (SSIM: {ssim_score2:.3f})")
    plt.colorbar()
    plt.axis('off')

    # 9. Image1重投影误差分布
    plt.subplot(3, 4, 9)
    plt.hist(reproj_errors1, bins=50, color='blue', alpha=0.7)
    plt.title(f"Image1重投影误差分布\n平均误差: {mean_error1:.2f}px, 最大误差: {max_error1:.2f}px")
    plt.xlabel('误差(像素)')
    plt.ylabel('点数')
    plt.grid(True)

    # 10. Image2重投影误差分布
    plt.subplot(3, 4, 10)
    plt.hist(reproj_errors2, bins=50, color='red', alpha=0.7)
    plt.title(f"Image2重投影误差分布\n平均误差: {mean_error2:.2f}px, 最大误差: {max_error2:.2f}px")
    plt.xlabel('误差(像素)')
    plt.ylabel('点数')
    plt.grid(True)

    # 11. 原始图像1
    plt.subplot(3, 4, 11)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title("原始Image1")
    plt.axis('off')

    # 12. 原始图像2
    plt.subplot(3, 4, 12)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title("原始Image2")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # 打印质量报告
    print("=" * 60)
    print("图像拼接质量检测报告")
    print("=" * 60)
    print(f"Stitched与Image1匹配点总数: {total_matches1}")
    print(f"Stitched与Image1内点数量: {inlier_count1} ({inlier_count1 / total_matches1 * 100:.1f}%)")
    print(f"Stitched与Image1平均重投影误差: {mean_error1:.2f} 像素")
    print(f"Stitched与Image1最大重投影误差: {max_error1:.2f} 像素")
    print(f"Stitched与Image1平均像素差异: {np.mean(diff_img1):.2f}")
    print(f"Stitched与Image1结构相似性(SSIM): {ssim_score1:.3f} (1.0为最佳)")
    print("-" * 60)
    print(f"Stitched与Image2匹配点总数: {total_matches2}")
    print(f"Stitched与Image2内点数量: {inlier_count2} ({inlier_count2 / total_matches2 * 100:.1f}%)")
    print(f"Stitched与Image2平均重投影误差: {mean_error2:.2f} 像素")
    print(f"Stitched与Image2最大重投影误差: {max_error2:.2f} 像素")
    print(f"Stitched与Image2平均像素差异: {np.mean(diff_img2):.2f}")
    print(f"Stitched与Image2结构相似性(SSIM): {ssim_score2:.3f} (1.0为最佳)")
    print("=" * 60)

    # 返回关键指标
    return {
        "matches_img1": total_matches1,
        "inliers_img1": inlier_count1,
        "inlier_ratio_img1": inlier_count1 / total_matches1,
        "mean_reproj_error_img1": mean_error1,
        "max_reproj_error_img1": max_error1,
        "mean_diff_img1": np.mean(diff_img1),
        "ssim_img1": ssim_score1,
        "matches_img2": total_matches2,
        "inliers_img2": inlier_count2,
        "inlier_ratio_img2": inlier_count2 / total_matches2,
        "mean_reproj_error_img2": mean_error2,
        "max_reproj_error_img2": max_error2,
        "mean_diff_img2": np.mean(diff_img2),
        "ssim_img2": ssim_score2
    }


# 使用示例
if __name__ == "__main__":
    # 替换为你的图像路径
    img1_path = "image1.jpg"  # 替换为您的第一张图像路径
    img2_path = "image2.jpg"  # 替换为您的第二张图像路径
    stitched_path = "output_panorama_no_box.jpg"  # 替换为您的拼接结果图像路径

    # 检查文件是否存在
    for path in [img1_path, img2_path, stitched_path]:
        if not os.path.exists(path):
            print(f"警告: 文件 {path} 不存在")

    results = detect_stitching_errors(img1_path, img2_path, stitched_path)