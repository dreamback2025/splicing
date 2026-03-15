import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def analyze_cotton_shadows(machine_path, manual_path, shadow_threshold=None):
    """
    分析棉花图像中黑色阴影区域的覆盖情况

    参数:
    machine_path: 机器拼接的图像路径
    manual_path: 手动拼接的图像路径
    shadow_threshold: 阴影检测的灰度阈值 (0-255)，如果为None则自动计算
    """
    # 读取图像
    machine = cv2.imread(machine_path)
    manual = cv2.imread(manual_path)

    if machine is None or manual is None:
        raise ValueError("无法读取图像文件，请检查路径是否正确")

    # 调整图像大小使其一致
    height, width = manual.shape[:2]
    machine_resized = cv2.resize(machine, (width, height))

    # 转换为灰度图
    gray_machine = cv2.cvtColor(machine_resized, cv2.COLOR_BGR2GRAY)
    gray_manual = cv2.cvtColor(manual, cv2.COLOR_BGR2GRAY)

    # 如果未提供阈值，则自动计算基于图像直方图的阈值
    if shadow_threshold is None:
        # 计算手动图像的直方图
        hist = cv2.calcHist([gray_manual], [0], None, [256], [0, 256])
        # 找到直方图的第一个谷底作为阈值（排除最暗的0-10范围）
        min_val = np.argmin(hist[10:100]) + 10
        shadow_threshold = min(70, max(20, min_val))  # 限制在20-70范围内
        print(f"自动计算的阴影阈值: {shadow_threshold}")

    # 首先进行图像对齐，确保比较的是相同区域
    try:
        # 创建ORB检测器（比SIFT更快且免费）
        orb = cv2.ORB_create(1000)

        # 检测关键点和描述符
        kp1, des1 = orb.detectAndCompute(gray_machine, None)
        kp2, des2 = orb.detectAndCompute(gray_manual, None)

        if des1 is not None and des2 is not None and len(des1) > 10 and len(des2) > 10:
            # 使用BFMatcher进行匹配
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)

            # 筛选好的匹配点
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = matches[:min(50, len(matches))]

            # 获取匹配点坐标
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            # 计算单应性矩阵
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            # 应用单应性变换对齐图像
            machine_aligned = cv2.warpPerspective(machine_resized, H, (width, height))
            gray_machine = cv2.cvtColor(machine_aligned, cv2.COLOR_BGR2GRAY)

            print(f"图像对齐成功，使用了 {len(good_matches)} 个匹配点")
        else:
            print("特征点不足，跳过对齐")
            machine_aligned = machine_resized
    except Exception as e:
        print(f"图像对齐失败: {e}")
        machine_aligned = machine_resized

    # 应用直方图均衡化以减少光照差异
    gray_machine_eq = cv2.equalizeHist(gray_machine)
    gray_manual_eq = cv2.equalizeHist(gray_manual)

    # 检测阴影区域 (低灰度值区域)
    _, manual_shadows = cv2.threshold(gray_manual_eq, shadow_threshold, 255, cv2.THRESH_BINARY_INV)
    _, machine_shadows = cv2.threshold(gray_machine_eq, shadow_threshold, 255, cv2.THRESH_BINARY_INV)

    # 形态学操作，去除噪声并连接相邻阴影区域
    kernel = np.ones((3, 3), np.uint8)  # 使用较小的核
    manual_shadows_clean = cv2.morphologyEx(manual_shadows, cv2.MORPH_CLOSE, kernel)
    machine_shadows_clean = cv2.morphologyEx(machine_shadows, cv2.MORPH_CLOSE, kernel)

    # 再次开运算去除小噪声
    manual_shadows_clean = cv2.morphologyEx(manual_shadows_clean, cv2.MORPH_OPEN, kernel)
    machine_shadows_clean = cv2.morphologyEx(machine_shadows_clean, cv2.MORPH_OPEN, kernel)

    # 计算阴影区域统计信息
    manual_shadow_area = np.sum(manual_shadows_clean > 0)
    machine_shadow_area = np.sum(machine_shadows_clean > 0)

    # 计算阴影覆盖率
    total_pixels = width * height
    manual_shadow_coverage = manual_shadow_area / total_pixels * 100
    machine_shadow_coverage = machine_shadow_area / total_pixels * 100

    # 找出重叠的阴影区域 (机器图覆盖了手动图的阴影)
    shadow_overlap = cv2.bitwise_and(manual_shadows_clean, machine_shadows_clean)
    shadow_overlap_area = np.sum(shadow_overlap > 0)

    # 找出未覆盖的阴影区域 (手动图有但机器图没有)
    shadow_missing = cv2.bitwise_and(manual_shadows_clean, cv2.bitwise_not(machine_shadows_clean))
    shadow_missing_area = np.sum(shadow_missing > 0)

    # 找出新增的阴影区域 (机器图有但手动图没有)
    shadow_added = cv2.bitwise_and(machine_shadows_clean, cv2.bitwise_not(manual_shadows_clean))
    shadow_added_area = np.sum(shadow_added > 0)

    # 计算阴影保留率
    if manual_shadow_area > 0:
        shadow_retention_rate = shadow_overlap_area / manual_shadow_area * 100
    else:
        shadow_retention_rate = 100  # 如果没有阴影，则保留率为100%

    # 创建可视化结果
    plt.figure(figsize=(20, 12))

    # 1. 原始图像对比
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(machine_aligned, cv2.COLOR_BGR2RGB))
    plt.title("机器拼接图(对齐后)")
    plt.axis('off')

    plt.subplot(2, 4, 2)
    plt.imshow(cv2.cvtColor(manual, cv2.COLOR_BGR2RGB))
    plt.title("手动拼接图")
    plt.axis('off')

    # 2. 阴影检测结果
    plt.subplot(2, 4, 3)
    plt.imshow(manual_shadows_clean, cmap='gray')
    plt.title(f"手动图阴影区域\n面积: {manual_shadow_area}像素 ({manual_shadow_coverage:.2f}%)")
    plt.axis('off')

    plt.subplot(2, 4, 4)
    plt.imshow(machine_shadows_clean, cmap='gray')
    plt.title(f"机器图阴影区域\n面积: {machine_shadow_area}像素 ({machine_shadow_coverage:.2f}%)")
    plt.axis('off')

    # 3. 阴影覆盖分析
    plt.subplot(2, 4, 5)
    # 创建彩色覆盖图: 红色=未覆盖, 绿色=已覆盖, 蓝色=新增
    coverage_map = np.zeros((height, width, 3), dtype=np.uint8)
    coverage_map[shadow_missing > 0] = [255, 0, 0]  # 红色: 未覆盖
    coverage_map[shadow_overlap > 0] = [0, 255, 0]  # 绿色: 已覆盖
    coverage_map[shadow_added > 0] = [0, 0, 255]  # 蓝色: 新增

    plt.imshow(coverage_map)
    plt.title("阴影覆盖分析\n红色:未覆盖, 绿色:已覆盖, 蓝色:新增")
    plt.axis('off')

    # 4. 阴影保留率饼图
    plt.subplot(2, 4, 6)
    labels = ['已覆盖阴影', '未覆盖阴影']
    sizes = [shadow_overlap_area, shadow_missing_area]
    colors = ['#4CAF50', '#F44336']

    if sum(sizes) > 0:
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
        plt.title(f"阴影保留率: {shadow_retention_rate:.1f}%")
    else:
        plt.text(0.5, 0.5, "无阴影区域", ha='center', va='center')
        plt.title("无阴影区域")

    # 5. 阴影面积对比柱状图
    plt.subplot(2, 4, 7)
    categories = ['手动图阴影', '机器图阴影', '已覆盖阴影', '未覆盖阴影', '新增阴影']
    values = [manual_shadow_area, machine_shadow_area, shadow_overlap_area,
              shadow_missing_area, shadow_added_area]
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336', '#9C27B0']

    bars = plt.bar(categories, values, color=colors)
    plt.title('阴影区域面积对比')
    plt.ylabel('像素数量')

    # 在柱状图上添加数值标签
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 f'{value}', ha='center', va='bottom')

    # 6. 阴影大小分布
    plt.subplot(2, 4, 8)
    # 计算手动图中每个阴影区域的大小
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(manual_shadows_clean, connectivity=8)

    if num_labels > 1:  # 如果有阴影区域
        shadow_sizes = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]  # 跳过背景
        plt.hist(shadow_sizes, bins=20, color='blue', alpha=0.7)
        plt.title('手动图中阴影大小分布')
        plt.xlabel('阴影大小(像素)')
        plt.ylabel('数量')
        plt.grid(True)
    else:
        plt.text(0.5, 0.5, "无阴影区域", ha='center', va='center')
        plt.title('无阴影区域')

    plt.tight_layout()
    plt.savefig('cotton_shadow_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印详细分析报告
    print("=" * 80)
    print("棉花内部黑色阴影覆盖分析报告")
    print("=" * 80)
    print(f"使用的阴影阈值: {shadow_threshold}")
    print(f"手动拼接图阴影面积: {manual_shadow_area}像素 ({manual_shadow_coverage:.2f}%)")
    print(f"机器拼接图阴影面积: {machine_shadow_area}像素 ({machine_shadow_coverage:.2f}%)")
    print(f"已覆盖阴影面积: {shadow_overlap_area}像素")
    print(f"未覆盖阴影面积: {shadow_missing_area}像素")
    print(f"新增阴影面积: {shadow_added_area}像素")
    print(f"阴影保留率: {shadow_retention_rate:.1f}%")

    if manual_shadow_area > 0:
        change_rate = (machine_shadow_area - manual_shadow_area) / manual_shadow_area * 100
        print(f"阴影变化率: {change_rate:.1f}%")

    # 分析不同大小阴影的保留情况
    if num_labels > 1:  # 如果有阴影区域
        small_shadows = 0
        medium_shadows = 0
        large_shadows = 0
        small_retained = 0
        medium_retained = 0
        large_retained = 0

        for i in range(1, num_labels):  # 跳过背景
            shadow_mask = (labels == i).astype(np.uint8) * 255
            shadow_size = stats[i, cv2.CC_STAT_AREA]

            # 检查这个阴影是否被保留
            retained = np.any(cv2.bitwise_and(shadow_mask, machine_shadows_clean) > 0)

            # 分类统计
            if shadow_size < 100:  # 小阴影
                small_shadows += 1
                if retained:
                    small_retained += 1
            elif shadow_size < 1000:  # 中等阴影
                medium_shadows += 1
                if retained:
                    medium_retained += 1
            else:  # 大阴影
                large_shadows += 1
                if retained:
                    large_retained += 1

        print("\n按大小分类的阴影保留情况:")
        if small_shadows > 0:
            print(f"小阴影(<100像素): {small_retained}/{small_shadows} ({small_retained / small_shadows * 100:.1f}%)")
        if medium_shadows > 0:
            print(
                f"中等阴影(100-1000像素): {medium_retained}/{medium_shadows} ({medium_retained / medium_shadows * 100:.1f}%)")
        if large_shadows > 0:
            print(f"大阴影(>1000像素): {large_retained}/{large_shadows} ({large_retained / large_shadows * 100:.1f}%)")

    print("=" * 80)

    # 返回关键指标
    return {
        "manual_shadow_area": manual_shadow_area,
        "machine_shadow_area": machine_shadow_area,
        "shadow_overlap_area": shadow_overlap_area,
        "shadow_missing_area": shadow_missing_area,
        "shadow_added_area": shadow_added_area,
        "shadow_retention_rate": shadow_retention_rate,
        "manual_shadow_coverage": manual_shadow_coverage,
        "machine_shadow_coverage": machine_shadow_coverage,
        "shadow_threshold": shadow_threshold
    }


# 使用示例
if __name__ == "__main__":
    # 图像路径
    machine_path = "merged_result.jpg"  # 机器拼接的图像
    manual_path = "result_before.jpg"  # 手动拼接的图像

    # 检查文件是否存在
    for path in [machine_path, manual_path]:
        if not os.path.exists(path):
            print(f"警告: 文件 {path} 不存在")
            exit()

    # 分析阴影覆盖情况
    try:
        # 尝试自动计算阈值
        results = analyze_cotton_shadows(machine_path, manual_path, shadow_threshold=None)

        # 如果自动阈值效果不好，可以手动指定阈值
        if results["shadow_retention_rate"] < 50:  # 保留率太低
            print("\n自动阈值效果不佳，尝试使用固定阈值...")
            for threshold in [30, 40, 50]:
                print(f"\n尝试阈值: {threshold}")
                results = analyze_cotton_shadows(machine_path, manual_path, shadow_threshold=threshold)
                if results["shadow_retention_rate"] > 70:  # 找到合适的阈值
                    break

        # 根据结果给出评价
        if results["shadow_retention_rate"] > 90:
            print("评价: 优秀 - 机器拼接几乎完全保留了所有阴影区域")
        elif results["shadow_retention_rate"] > 70:
            print("评价: 良好 - 机器拼接保留了大部分阴影区域")
        elif results["shadow_retention_rate"] > 50:
            print("评价: 一般 - 机器拼接保留了一半左右的阴影区域")
        else:
            print("评价: 较差 - 机器拼接丢失了大量阴影区域")

        if results["shadow_added_area"] > results["manual_shadow_area"] * 0.1:
            print("注意: 机器拼接引入了较多新的阴影区域")

    except Exception as e:
        print(f"处理图像时出错: {e}")