#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
shadow_split_L_R_final_enhanced.py - 增强版，检测所有重复阴影包括小阴影
左图 = 黑线以左（含黑线）
右图 = 黑线以右（含黑线）→ 确保完整分割到原图最右端
"""
import os
import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import pandas as pd
from tqdm import tqdm
import json
import traceback

# ---------------- 参数 ----------------
ROOT_DIR = r'zu'  # 数据根目录
OUT_DIR = r'report'  # 输出目录
SHADOW_THRESH = None  # None=自动
MORPH_KERNEL = (2, 2)  # 更小的核以保留小阴影
MIN_SHADOW_AREA = 5  # 最小阴影面积，检测小阴影
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------- 小工具 ----------------
def load_gray(p):
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f'找不到图片: {p}')
    return img


def get_shadow_mask_enhanced(gray, thresh=None):
    """
    增强版阴影检测，更好地检测小阴影
    """
    if thresh is None:
        # 更敏感的自动阈值检测
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        # 寻找暗区域的最佳阈值
        dark_region = hist[:100]  # 关注暗区域
        min_val = np.argmin(dark_region[10:80]) + 10
        thresh = min(60, max(15, min_val))  # 更低的阈值以检测更多阴影

    # 使用自适应阈值来检测局部阴影
    adaptive_thresh = cv2.adaptiveThreshold(
        cv2.equalizeHist(gray), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # 全局阈值
    _, global_thresh = cv2.threshold(cv2.equalizeHist(gray), thresh, 255, cv2.THRESH_BINARY_INV)

    # 结合两种方法
    combined_mask = cv2.bitwise_or(adaptive_thresh, global_thresh)

    # 更温和的形态学操作以保留小阴影
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)

    # 先开运算去除噪声，然后闭运算连接相近的小阴影
    mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)

    # 可选：使用连通组件分析来过滤噪声，但保留小阴影
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    enhanced_mask = np.zeros_like(mask)
    for i in range(1, num_labels):  # 跳过背景
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= MIN_SHADOW_AREA:  # 只保留大于最小面积的区域
            enhanced_mask[labels == i] = 255

    return enhanced_mask, int(thresh)


def find_or_estimate_blackline(group_dir, img1):
    for d in [group_dir, os.path.dirname(group_dir), ROOT_DIR]:
        f = os.path.join(d, "blackline_pos.json")
        if os.path.isfile(f):
            with open(f, encoding='utf-8') as _f:
                blk = json.load(_f)
                return int(blk['left_x']), int(blk['right_x'])
    w = img1.shape[1]
    left_x = int(w * 0.45)
    print(f'{group_dir} 未找到 blackline_pos.json，已自动估线 left_x={left_x}')
    return left_x, left_x


def resize_to_target(img, target_h):
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    if h == target_h:
        return img
    new_w = int(w * target_h / h)
    return cv2.resize(img, (new_w, target_h))


def colorize_all_shadows(gray, mask, color):
    """标出所有阴影区域"""
    if gray.shape != mask.shape:
        mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]))
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    overlay = rgb.copy()
    overlay[mask > 0] = color
    # 使用更高的透明度来突出显示阴影
    blended = cv2.addWeighted(rgb, 0.4, overlay, 0.6, 0)
    return blended.astype(np.uint8)


def colorize_overlap(gray, mask, color):
    """标出重叠阴影区域"""
    if gray.shape != mask.shape:
        mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]))
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    overlay = rgb.copy()
    overlay[mask > 0] = color
    blended = cv2.addWeighted(rgb, 0.55, overlay, 0.45, 0)
    return blended.astype(np.uint8)


def analyze_shadow_details(mask, name):
    """分析阴影的详细特征"""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    details = {
        'total_area': int(np.sum(mask > 0)),
        'num_shadows': num_labels - 1,  # 减去背景
        'avg_area': 0,
        'max_area': 0,
        'min_area': float('inf'),
        'small_shadows_count': 0  # 小阴影数量（面积 < 50）
    }

    if num_labels > 1:
        areas = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            areas.append(area)
            details['max_area'] = max(details['max_area'], area)
            details['min_area'] = min(details['min_area'], area)
            if area < 50:  # 小阴影
                details['small_shadows_count'] += 1

        details['avg_area'] = np.mean(areas) if areas else 0

    return details


# ---------------- 单组分析 ----------------
def analyse_one(group_dir):
    try:
        # 1. 读图
        p1 = os.path.join(group_dir, 'image1.jpg')
        p2 = os.path.join(group_dir, 'image2.jpg')
        pm = os.path.join(group_dir, 'merged_result.jpg')
        img1 = cv2.imread(p1)
        img2 = cv2.imread(p2)
        mer = cv2.imread(pm)
        if any(v is None for v in (img1, img2, mer)):
            raise ValueError("图像读取失败")
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        hm, wm = mer.shape[:2]

        # 2. 黑线（只读坐标）
        left_x, right_x = find_or_estimate_blackline(group_dir, img1)
        left_x = max(0, min(left_x, w1 - 1))
        right_x = max(0, min(right_x, w2 - 1))

        # 3. 角色判定
        def determine_roles(img1, img2, lx1, lx2, w1, w2):
            def margin(x, img_w):
                if x is None: return 9999, 9999
                return x, img_w - x

            l1_left, l1_right = margin(lx1, w1)
            l2_left, l2_right = margin(lx2, w2)
            edge_cap = max(30, int(min(w1, w2) * 0.05))

            # 黑线靠左 ⇒ 它是右图
            if l1_left < l2_left and l1_left < edge_cap:
                return False, lx2, lx1  # img1 右图
            elif l2_left < l1_left and l2_left < edge_cap:
                return True, lx1, lx2  # img1 左图
            else:
                cx1 = lx1 if lx1 is not None else -1
                cx2 = lx2 if lx2 is not None else -1
                is_img1_left = cx1 <= cx2
                return (is_img1_left), (lx1 or 0), (lx2 or 0)

        is_img1_left, left_x_orig, right_x_orig = determine_roles(img1, img2, left_x, right_x, w1, w2)

        # 4. 修复分割逻辑：确保右图完整分割到最右端
        if is_img1_left:
            # img1是左图，img2是右图
            left_orig = img1[:, :left_x_orig + 1] if left_x_orig < w1 - 1 else img1
            right_orig = img2[:, right_x_orig:] if right_x_orig < w2 else img2[:, -1:]  # 确保有内容

            # 合并图的分割
            left_mer = mer[:, :left_x_orig] if left_x_orig < wm else mer[:, :wm // 2]
            right_mer = mer[:, right_x_orig:] if right_x_orig < wm else mer[:, wm // 2:]
        else:
            # img1是右图，img2是左图
            left_orig = img2[:, :left_x_orig + 1] if left_x_orig < w2 - 1 else img2
            right_orig = img1[:, right_x_orig:] if right_x_orig < w1 else img1[:, -1:]

            # 合并图的分割
            left_mer = mer[:, :left_x_orig] if left_x_orig < wm else mer[:, :wm // 2]
            right_mer = mer[:, right_x_orig:] if right_x_orig < wm else mer[:, wm // 2:]

        # 5. 兜底检查：确保分割后的图像不为空
        def validate_image(img, name):
            if img is None or img.size == 0:
                print(f"警告: {name} 分割后为空，使用备用分割")
                return None
            h, w = img.shape[:2]
            if w < 10:  # 宽度太小
                print(f"警告: {name} 宽度过小({w}px)，使用备用分割")
                return None
            return img

        # 备用分割方案：如果常规分割失败，使用简单的一半分割
        if validate_image(left_orig, "左原图") is None:
            left_orig = img1[:, :w1 // 2] if is_img1_left else img2[:, :w2 // 2]
        if validate_image(right_orig, "右原图") is None:
            right_orig = img1[:, w1 // 2:] if not is_img1_left else img2[:, w2 // 2:]
        if validate_image(left_mer, "左合并图") is None:
            left_mer = mer[:, :wm // 2]
        if validate_image(right_mer, "右合并图") is None:
            right_mer = mer[:, wm // 2:]

        # 最终验证
        if any(img is None or img.size == 0 for img in [left_orig, right_orig, left_mer, right_mer]):
            raise ValueError("分割后图像为空")

        # 6. 统一高度 & 灰度 & mask
        target_h = max(h1, h2, hm)
        left_orig = resize_to_target(left_orig, target_h)
        right_orig = resize_to_target(right_orig, target_h)
        left_mer = resize_to_target(left_mer, target_h)
        right_mer = resize_to_target(right_mer, target_h)

        # 再次验证调整大小后的图像
        if any(img.size == 0 for img in [left_orig, right_orig, left_mer, right_mer]):
            raise ValueError("调整大小后图像为空")

        g1 = cv2.cvtColor(left_orig, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(right_orig, cv2.COLOR_BGR2GRAY)
        gml = cv2.cvtColor(left_mer, cv2.COLOR_BGR2GRAY)
        gmr = cv2.cvtColor(right_mer, cv2.COLOR_BGR2GRAY)

        # 使用增强版阴影检测
        s1, thresh = get_shadow_mask_enhanced(g1, SHADOW_THRESH)
        s2, _ = get_shadow_mask_enhanced(g2, thresh)
        sml, _ = get_shadow_mask_enhanced(gml, thresh)
        smr, _ = get_shadow_mask_enhanced(gmr, thresh)

        # 分析阴影细节
        s1_details = analyze_shadow_details(s1, "原图左")
        s2_details = analyze_shadow_details(s2, "原图右")
        sml_details = analyze_shadow_details(sml, "合并图左")
        smr_details = analyze_shadow_details(smr, "合并图右")

        sm_full = np.hstack([sml, smr])
        area_orig = int(np.sum(s1 > 0)) + int(np.sum(s2 > 0))
        area_merged = int(np.sum(sml > 0)) + int(np.sum(smr > 0))
        total_px = target_h * (g1.shape[1] + g2.shape[1])
        cov_orig = area_orig / total_px * 100
        cov_merged = area_merged / (target_h * (gml.shape[1] + gmr.shape[1])) * 100

        mask_orig_union = np.hstack([
            cv2.resize(s1, (gml.shape[1], target_h)),
            cv2.resize(s2, (gmr.shape[1], target_h))
        ])
        mask_repeat = cv2.bitwise_and(mask_orig_union, sm_full)
        area_ov = int(np.sum(mask_repeat > 0))
        retention = (area_ov / (area_orig + 1e-9)) * 100

        # 7. 增强绘图（12 宫格）- 标出所有阴影
        plt.figure(figsize=(30, 15))

        # 第一行：原图像 + 所有阴影标记
        plt.subplot(3, 4, 1)
        plt.imshow(cv2.cvtColor(left_orig, cv2.COLOR_BGR2RGB))
        plt.title(f"原图-左 ({left_orig.shape[1]}x{left_orig.shape[0]})"), plt.axis('off')

        plt.subplot(3, 4, 2)
        plt.imshow(cv2.cvtColor(right_orig, cv2.COLOR_BGR2RGB))
        plt.title(f"原图-右 ({right_orig.shape[1]}x{right_orig.shape[0]})"), plt.axis('off')

        plt.subplot(3, 4, 3)
        plt.imshow(cv2.cvtColor(left_mer, cv2.COLOR_BGR2RGB))
        plt.title(f"merged-左 ({left_mer.shape[1]}x{left_mer.shape[0]})"), plt.axis('off')

        plt.subplot(3, 4, 4)
        plt.imshow(cv2.cvtColor(right_mer, cv2.COLOR_BGR2RGB))
        plt.title(f"merged-右 ({right_mer.shape[1]}x{right_mer.shape[0]})"), plt.axis('off')

        # 第二行：所有阴影标记（原图和合并图）
        plt.subplot(3, 4, 5)
        # 原图左所有阴影（蓝色）
        all_shadows_left_orig = colorize_all_shadows(g1, s1, (255, 0, 0))  # 红色
        plt.imshow(all_shadows_left_orig)
        plt.title("原图左所有阴影"), plt.axis('off')

        plt.subplot(3, 4, 6)
        # 原图右所有阴影（蓝色）
        all_shadows_right_orig = colorize_all_shadows(g2, s2, (255, 0, 0))  # 红色
        plt.imshow(all_shadows_right_orig)
        plt.title("原图右所有阴影"), plt.axis('off')

        plt.subplot(3, 4, 7)
        # 合并图左所有阴影（绿色）
        all_shadows_left_mer = colorize_all_shadows(gml, sml, (0, 255, 0))  # 绿色
        plt.imshow(all_shadows_left_mer)
        plt.title("合并图左所有阴影"), plt.axis('off')

        plt.subplot(3, 4, 8)
        # 合并图右所有阴影（绿色）
        all_shadows_right_mer = colorize_all_shadows(gmr, smr, (0, 255, 0))  # 绿色
        plt.imshow(all_shadows_right_mer)
        plt.title("合并图右所有阴影"), plt.axis('off')

        # 第三行：重复阴影和统计信息
        plt.subplot(3, 4, 9)
        repeat_left_orig = colorize_overlap(
            cv2.resize(g1, (gml.shape[1], target_h)),
            cv2.resize(mask_repeat[:, :gml.shape[1]], (gml.shape[1], target_h)),
            (255, 0, 0)  # 红色
        )
        plt.imshow(repeat_left_orig)
        plt.title("原图左重复阴影"), plt.axis('off')

        plt.subplot(3, 4, 10)
        repeat_right_orig = colorize_overlap(
            cv2.resize(g2, (gmr.shape[1], target_h)),
            cv2.resize(mask_repeat[:, gml.shape[1]:], (gmr.shape[1], target_h)),
            (255, 0, 0)  # 红色
        )
        plt.imshow(repeat_right_orig)
        plt.title("原图右重复阴影"), plt.axis('off')

        plt.subplot(3, 4, 11)
        repeat_left_mer = colorize_overlap(
            gml,
            mask_repeat[:, :gml.shape[1]],
            (0, 255, 0)  # 绿色
        )
        plt.imshow(repeat_left_mer)
        plt.title("merged左重复阴影"), plt.axis('off')

        plt.subplot(3, 4, 12)
        # 阴影统计信息
        stats_text = f"""
阴影统计信息:
阈值: {thresh}
保留率: {retention:.1f}%
原图覆盖率: {cov_orig:.2f}%
合并图覆盖率: {cov_merged:.2f}%

原图左阴影:
- 数量: {s1_details['num_shadows']}
- 总面积: {s1_details['total_area']}
- 小阴影: {s1_details['small_shadows_count']}

原图右阴影:
- 数量: {s2_details['num_shadows']}
- 总面积: {s2_details['total_area']}
- 小阴影: {s2_details['small_shadows_count']}

合并图左阴影:
- 数量: {sml_details['num_shadows']}
- 总面积: {sml_details['total_area']}
- 小阴影: {sml_details['small_shadows_count']}

合并图右阴影:
- 数量: {smr_details['num_shadows']}
- 总面积: {smr_details['total_area']}
- 小阴影: {smr_details['small_shadows_count']}
        """
        plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.axis('off')

        plt.tight_layout()
        out_png = os.path.join(group_dir, 'cotton_shadow_analysis_enhanced.png')
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'增强检测报告图已保存：{out_png}')

        return {
            'folder': os.path.basename(group_dir),
            'retention_rate': retention,
            'coverage_original': cov_orig,
            'coverage_merged': cov_merged,
            'threshold': thresh,
            'left_width': left_orig.shape[1],
            'right_width': right_orig.shape[1],
            'orig_left_shadows': s1_details['num_shadows'],
            'orig_right_shadows': s2_details['num_shadows'],
            'merged_left_shadows': sml_details['num_shadows'],
            'merged_right_shadows': smr_details['num_shadows'],
            'small_shadows_orig': s1_details['small_shadows_count'] + s2_details['small_shadows_count'],
            'small_shadows_merged': sml_details['small_shadows_count'] + smr_details['small_shadows_count'],
            'total_shadow_area_orig': area_orig,
            'total_shadow_area_merged': area_merged
        }

    except Exception as e:
        print(f'分析失败 {group_dir}: {e}')
        print(traceback.format_exc())
        return None


# ---------------- 批量入口 ----------------
def collect_groups(root):
    groups = []
    for cur, _, files in os.walk(root):
        if {'image1.jpg', 'image2.jpg', 'merged_result.jpg'}.issubset(files):
            groups.append(cur)
    return groups


def draw_summary(results):
    if not results:
        print('没有结果可绘制汇总图')
        return

    folders = [r['folder'] for r in results]
    ret = [r['retention_rate'] for r in results]
    covO = [r['coverage_original'] for r in results]
    covM = [r['coverage_merged'] for r in results]
    left_w = [r.get('left_width', 0) for r in results]
    right_w = [r.get('right_width', 0) for r in results]

    # 新增的阴影统计
    orig_shadows = [r.get('orig_left_shadows', 0) + r.get('orig_right_shadows', 0) for r in results]
    merged_shadows = [r.get('merged_left_shadows', 0) + r.get('merged_right_shadows', 0) for r in results]
    small_shadows_orig = [r.get('small_shadows_orig', 0) for r in results]
    small_shadows_merged = [r.get('small_shadows_merged', 0) for r in results]

    plt.figure(figsize=(22, 15))

    # 1 保留率 bar
    plt.subplot(3, 3, 1)
    x = np.arange(len(folders))
    plt.bar(x, ret, color='skyblue', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('阴影保留率 (%)')
    plt.title('各文件夹阴影保留率对比')
    plt.grid(alpha=0.3)

    # 2 覆盖率双 bar
    plt.subplot(3, 3, 2)
    w = 0.35
    plt.bar(x - w / 2, covO, w, label='原图覆盖率', alpha=0.7)
    plt.bar(x + w / 2, covM, w, label='拼接图覆盖率', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('覆盖率 (%)')
    plt.title('阴影覆盖率对比')
    plt.legend()
    plt.grid(alpha=0.3)

    # 3 阴影数量对比
    plt.subplot(3, 3, 3)
    plt.bar(x - w / 2, orig_shadows, w, label='原图阴影数量', alpha=0.7)
    plt.bar(x + w / 2, merged_shadows, w, label='合并图阴影数量', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('阴影数量')
    plt.title('阴影数量对比')
    plt.legend()
    plt.grid(alpha=0.3)

    # 4 小阴影数量
    plt.subplot(3, 3, 4)
    plt.bar(x - w / 2, small_shadows_orig, w, label='原图小阴影', alpha=0.7, color='lightcoral')
    plt.bar(x + w / 2, small_shadows_merged, w, label='合并图小阴影', alpha=0.7, color='lightgreen')
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('小阴影数量')
    plt.title('小阴影数量对比 (面积 < 50)')
    plt.legend()
    plt.grid(alpha=0.3)

    # 5 分割宽度对比
    plt.subplot(3, 3, 5)
    plt.bar(x - w / 2, left_w, w, label='左图宽度', alpha=0.7)
    plt.bar(x + w / 2, right_w, w, label='右图宽度', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('像素宽度')
    plt.title('左右图分割宽度对比')
    plt.legend()
    plt.grid(alpha=0.3)

    # 6 总体统计
    plt.subplot(3, 3, 6)
    stats_data = [
        np.mean(ret), np.std(ret),
        np.mean(orig_shadows), np.mean(merged_shadows),
        np.mean(small_shadows_orig), np.mean(small_shadows_merged)
    ]
    stats_labels = ['平均保留率', '保留率标准差', '平均原图阴影数', '平均合并图阴影数', '平均原图小阴影',
                    '平均合并图小阴影']
    colors = ['lightcoral', 'lightblue', 'lightgreen', 'lightyellow', 'lightpink', 'lightcyan']
    plt.bar(stats_labels, stats_data, color=colors)
    plt.xticks(rotation=45, ha='right')
    for i, v in enumerate(stats_data):
        plt.text(i, v + max(stats_data) * 0.01, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
    plt.title('总体统计信息')

    # 7 保留率分布直方图
    plt.subplot(3, 3, 7)
    plt.hist(ret, bins=min(10, len(ret)), alpha=0.7, color='purple', edgecolor='k')
    plt.xlabel('阴影保留率 (%)')
    plt.ylabel('频次')
    plt.title('阴影保留率分布')
    plt.grid(alpha=0.3)

    # 8 宽度比例
    plt.subplot(3, 3, 8)
    width_ratio = [l / (l + r) if (l + r) > 0 else 0 for l, r in zip(left_w, right_w)]
    plt.bar(x, width_ratio, color='orange', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('左图宽度比例')
    plt.title('左右图宽度比例')
    plt.grid(alpha=0.3)

    # 9 小阴影比例
    plt.subplot(3, 3, 9)
    small_ratio_orig = [s / (o + 1e-9) for s, o in zip(small_shadows_orig, orig_shadows)]
    small_ratio_merged = [s / (m + 1e-9) for s, m in zip(small_shadows_merged, merged_shadows)]
    plt.bar(x - w / 2, small_ratio_orig, w, label='原图小阴影比例', alpha=0.7)
    plt.bar(x + w / 2, small_ratio_merged, w, label='合并图小阴影比例', alpha=0.7)
    plt.xticks(x, folders, rotation=45, ha='right')
    plt.ylabel('小阴影比例')
    plt.title('小阴影在总阴影中的比例')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    summary_png = os.path.join(OUT_DIR, 'batch_shadow_analysis_enhanced_summary.png')
    plt.savefig(summary_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'增强汇总报告图已保存 → {summary_png}')


def main():
    groups = collect_groups(ROOT_DIR)
    if not groups:
        print('未找到任何完整三图组，程序退出。')
        return

    results = []
    for g in tqdm(groups, desc='分析进度'):
        r = analyse_one(g)
        if r:
            results.append(r)

    if results:
        df = pd.DataFrame(results)
        csv_path = os.path.join(OUT_DIR, 'shadow_metrics_enhanced_detail.csv')
        df.to_csv(csv_path, index=False, float_format='%.2f')
        print(f'增强明细 CSV 已保存 → {csv_path}')
        draw_summary(results)
    else:
        print('没有成功分析的结果可汇总')


if __name__ == '__main__':
    main()