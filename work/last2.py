# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
import logging
from scipy import stats
import json  # 添加json模块

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# -------------------- 带偏移返回的边界修剪 --------------------
def trim_uniform_borders_with_offset(img, max_border_ratio=0.12, strip=10, std_thresh=6.0, low_mean=15, high_mean=240):
    """
    去除四周低方差的纯色边界（黑边/白边等），并返回水平与垂直偏移用于坐标回映射。
    返回：cropped, offset_x, offset_y
    """
    h, w = img.shape[:2]
    max_left = min(int(w * max_border_ratio), w // 3)
    max_right = w - max_left
    max_top = min(int(h * max_border_ratio), h // 3)
    max_bottom = h - max_top
    # 若图太小直接返回
    if h < 50 or w < 50:
        return img, 0, 0

    def is_uniform_region(region):
        m = float(region.mean())
        s = float(region.std())
        # 均值接近极暗或极亮，且方差很低，判为边框
        return s < std_thresh and (m < low_mean or m > high_mean)

    left = 0
    while left + strip < max_left:
        col = img[:, left:left + strip]
        if is_uniform_region(col):
            left += strip
        else:
            break
    right = w
    while right - strip > max_right:
        col = img[:, right - strip:right]
        if is_uniform_region(col):
            right -= strip
        else:
            break
    top = 0
    while top + strip < max_top:
        row = img[top:top + strip, :]
        if is_uniform_region(row):
            top += strip
        else:
            break
    bottom = h
    while bottom - strip > max_bottom:
        row = img[bottom - strip:bottom, :]
        if is_uniform_region(row):
            bottom -= strip
        else:
            break
    # 防止裁过头
    min_width = max(50, int(0.3 * w))
    min_height = max(50, int(0.3 * h))
    if right - left < min_width:
        left = max(0, (w - min_width) // 2)
        right = left + min_width
    if bottom - top < min_height:
        top = max(0, (h - min_height) // 2)
        bottom = top + min_height
    cropped = img[top:bottom, left:right]
    if cropped.size == 0:  # 极端情况回退
        return img, 0, 0
    return cropped, left, top


# -------------------- 细线检测优化（用于多尺度） --------------------
def find_vertical_line_enhanced(image, side='any', edge_margin_ratio=0.08):
    """
    专门优化用于检测细黑线的函数（用于多尺度组合）
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 1. 对比度增强
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # 2. 轻微高斯
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    # 3. 自适应阈值
    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 4
    )
    # 4. 垂直核
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    vertical = cv2.dilate(vertical, v_kernel, iterations=1)
    # 5. 投影
    projection = np.sum(vertical, axis=0).astype(np.float32) / 255.0
    projection_smooth = cv2.GaussianBlur(projection.reshape(1, -1), (21, 1), 0).ravel()
    if np.max(projection_smooth) < 2:
        return None, None
    peak_threshold = max(1.5, np.max(projection_smooth) * 0.25)
    peaks = np.where(projection_smooth > peak_threshold)[0]
    if len(peaks) == 0:
        return None, None
    clusters = []
    curr = [peaks[0]]
    for i in range(1, len(peaks)):
        if peaks[i] - curr[-1] < 15:
            curr.append(peaks[i])
        else:
            if len(curr) >= 3:
                clusters.append(curr)
            curr = [peaks[i]]
    if curr and len(curr) >= 3:
        clusters.append(curr)
    if not clusters:
        return None, None
    img_width = image.shape[1]
    margin = max(int(img_width * edge_margin_ratio), 80)
    valid_clusters = []
    for c in clusters:
        cx = int(np.mean(c))
        if cx < margin or cx > (img_width - margin):
            continue
        valid_clusters.append(c)
    if side == 'right':
        valid_clusters = [c for c in valid_clusters if np.mean(c) > img_width * 0.6]
    elif side == 'left':
        valid_clusters = [c for c in valid_clusters if np.mean(c) < img_width * 0.4]
    if not valid_clusters:
        return None, None
    best = max(valid_clusters, key=lambda c: np.sum(projection_smooth[c]))
    x = int(np.median(best))
    w = len(best)
    w_adjusted = max(3, min(w * 2, 20))
    return x, w_adjusted


# -------------------- 边缘检测备用方法 --------------------
def find_line_by_edges_enhanced(image):
    """
    增强的边缘检测方法，专门针对细线
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=image.shape[0] * 0.5,
        maxLineGap=20
    )
    if lines is None:
        return None, None
    vertical_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(x1 - x2) < 3:
            vertical_lines.append((x1, y1, x2, y2))
    if not vertical_lines:
        return None, None
    x_coords = [x for line in vertical_lines for x in (line[0], line[2])]
    kde = stats.gaussian_kde(x_coords)
    x_range = np.linspace(min(x_coords), max(x_coords), 100)
    densities = kde(x_range)
    peak_x = x_range[np.argmax(densities)]
    near_peak = [x for x in x_coords if abs(x - peak_x) < 10]
    if not near_peak:
        return None, None
    line_width = int(np.std(near_peak) * 2)
    line_width = max(3, min(line_width, 15))
    return int(peak_x), line_width


# -------------------- 多尺度检测方法 --------------------
def find_line_multiscale(image, side='any', edge_margin_ratio=0.08):
    """
    多尺度黑线检测，提高对细线的敏感性
    """
    results = []
    scales = [1.0, 0.8, 1.2]
    for scale in scales:
        if scale != 1.0:
            h, w = image.shape[:2]
            new_w = int(w * scale)
            new_h = int(h * scale)
            scaled_img = cv2.resize(image, (new_w, new_h))
        else:
            scaled_img = image
        x, w_ = find_vertical_line_enhanced(scaled_img, side, edge_margin_ratio)
        if x is not None:
            if scale != 1.0:
                x = int(x / scale)
                w_ = int(w_ / scale)
            results.append((x, w_))
    if not results:
        return None, None
    x_values = [r[0] for r in results]
    median_x = np.median(x_values)
    best_idx = np.argmin([abs(r[0] - median_x) for r in results])
    return results[best_idx]


# -------------------- 原始黑线检测函数 --------------------
def find_vertical_line(image, side='any', edge_margin_ratio=0.08):
    """
    在图像中查找竖直黑线。
    - 自动增强+自适应阈值+形态学分离竖线
    - 忽略左右边缘附近的候选（避免把边界当黑线）
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(gray)
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 51, 5
    )
    kernel_w = max(30, image.shape[1] // 50)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w * 5, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_w * 2))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    cleaned = cv2.subtract(binary, horizontal)
    vertical = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, v_kernel)
    vertical = cv2.dilate(vertical, v_kernel, iterations=2)
    projection = np.sum(vertical, axis=0).astype(np.float32) / 255.0
    projection_smooth = cv2.GaussianBlur(projection.reshape(1, -1), (51, 1), 0).ravel()
    if np.max(projection_smooth) < 5:
        return None, None
    peak_threshold = np.max(projection_smooth) * 0.5
    peaks = np.where(projection_smooth > peak_threshold)[0]
    if len(peaks) == 0:
        return None, None
    clusters = []
    curr = [peaks[0]]
    for i in range(1, len(peaks)):
        if peaks[i] - curr[-1] < 30:
            curr.append(peaks[i])
        else:
            clusters.append(curr)
            curr = [peaks[i]]
    if curr:
        clusters.append(curr)
    img_width = image.shape[1]
    margin = max(int(img_width * edge_margin_ratio), 80)
    valid_clusters = []
    for c in clusters:
        cx = int(np.mean(c))
        if cx < margin or cx > (img_width - margin):
            continue
        valid_clusters.append(c)
    if side == 'right':
        valid_clusters = [c for c in valid_clusters if np.mean(c) > img_width * 0.6]
    elif side == 'left':
        valid_clusters = [c for c in valid_clusters if np.mean(c) < img_width * 0.4]
    if not valid_clusters:
        return None, None
    best = max(valid_clusters, key=lambda c: np.sum(projection_smooth[c]))
    x = int(np.median(best))
    w = len(best)
    return x, w


# -------------------- 亮度对比度调整（仅用于检测增强） --------------------
def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """
    调整图像亮度和对比度（仅用于检测阶段增强，不用于最终拼接）
    """
    if brightness != 0:
        shadow = brightness if brightness > 0 else 0
        highlight = 255 if brightness > 0 else 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        buf = cv2.addWeighted(img, alpha_b, img, 0, gamma_b)
    else:
        buf = img.copy()
    if contrast != 0:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        buf = cv2.addWeighted(buf, alpha_c, buf, 0, gamma_c)
    return buf


# -------------------- 垂直对齐（仅上下） --------------------
def align_vertical_by_cotton_region(img1, img2):
    """
    基于棉花起始行对齐：找到图像中从上往下第一个亮区（棉花开始）
    然后上下移动图像对齐该行。仅改变垂直方向，不改变水平坐标。
    """

    def get_cotton_start_row(img, top_check=300):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        top_check = min(top_check, gray.shape[0])
        row_avg = np.mean(gray[:top_check], axis=1)
        grad = np.gradient(row_avg)
        bright_start = np.where(grad > 20)[0]
        if len(bright_start) > 0:
            return int(bright_start[0])
        else:
            return top_check // 2

    start1 = get_cotton_start_row(img1)
    start2 = get_cotton_start_row(img2)
    dy = start1 - start2  # img2 需要移动 dy 像素
    if dy > 0:
        pad = np.zeros((dy, img2.shape[1], 3), dtype=np.uint8)
        aligned_img2 = np.vstack([pad, img2])
    elif dy < 0:
        dy_abs = abs(dy)
        dy_abs = min(dy_abs, img2.shape[0] - 1)
        aligned_img2 = img2[dy_abs:]
    else:
        aligned_img2 = img2
    return img1, aligned_img2


# -------------------- 左右角色判定（返回标签，便于回溯对应原图） --------------------
def determine_left_right_with_tags(img1, img2, lx1, lx2, w1, w2, lw1, lw2, edge_cap=500):
    """
    根据黑线到左右边界的距离判断图像角色，返回：
    - 左：("img1_left" or "img2_left", 检测图, x, w)
    - 右：("img1_right" or "img2_right", 检测图, x, w)
    """
    if lx1 is None and lx2 is None:
        logger.warning("未检测到黑线，按默认顺序")
        return ("img1_left", img1, lx1, lw1 or 0), ("img2_right", img2, lx2, lw2 or 0)
    left_margin1 = lx1 if lx1 is not None else 9999
    right_margin1 = w1 - (lx1 + (lw1 or 0)) if lx1 is not None else 9999
    left_margin2 = lx2 if lx2 is not None else 9999
    right_margin2 = w2 - (lx2 + (lw2 or 0)) if lx2 is not None else 9999
    logger.info(f"img1: line_x={lx1}, left_margin={left_margin1:.1f}, right_margin={right_margin1:.1f}")
    logger.info(f"img2: line_x={lx2}, left_margin={left_margin2:.1f}, right_margin={right_margin2:.1f}")
    is_img1_left = right_margin1 < left_margin1 and right_margin1 <= right_margin2 and right_margin1 < edge_cap
    is_img2_left = right_margin2 < left_margin2 and right_margin2 <= right_margin1 and right_margin2 < edge_cap
    if is_img1_left and not is_img2_left:
        logger.info("角色判定: img1=左, img2=右")
        return ("img1_left", img1, lx1, lw1 or 0), ("img2_right", img2, lx2, lw2 or 0)
    elif is_img2_left and not is_img1_left:
        logger.info("角色判定: img2=左, img1=右")
        return ("img2_left", img2, lx2, lw2 or 0), ("img1_right", img1, lx1, lw1 or 0)
    else:
        cx1 = lx1 + (lw1 or 0) / 2 if lx1 is not None else -1
        cx2 = lx2 + (lw2 or 0) / 2 if lx2 is not None else -1
        if cx1 > cx2:
            logger.info("位置模糊，按中心判定: img1=左, img2=右")
            return ("img1_left", img1, lx1, lw1 or 0), ("img2_right", img2, lx2, lw2 or 0)
        else:
            logger.info("位置模糊，按中心判定: img2=左, img1=右")
            return ("img2_left", img2, lx2, lw2 or 0), ("img1_right", img1, lx1, lw1 or 0)


# -------------------- 余弦羽化融合（不做曝光补偿，避免色差） --------------------
def cosine_feather_blend(left_img, right_img, overlap):
    """
    只做余弦羽化，不做任何增益/偏置，保证与原图零色差（除了重叠区域的混合）
    """
    h = max(left_img.shape[0], right_img.shape[0])

    def pad_to_h(img, th):
        if img.shape[0] >= th:
            return img
        pad = np.zeros((th - img.shape[0], img.shape[1], 3), dtype=np.uint8)
        return np.vstack([img, pad])

    L = pad_to_h(left_img, h)
    R = pad_to_h(right_img, h)
    total_w = L.shape[1] + R.shape[1] - overlap
    canvas_l = np.zeros((h, total_w, 3), dtype=np.float32)
    canvas_r = np.zeros((h, total_w, 3), dtype=np.float32)
    canvas_l[:, :L.shape[1]] = L.astype(np.float32)
    canvas_r[:, L.shape[1] - overlap:] = R.astype(np.float32)
    mask = np.zeros((h, total_w), dtype=np.float32)
    mask[:, :L.shape[1] - overlap] = 1.0
    t = np.linspace(0, np.pi, overlap, endpoint=True, dtype=np.float32)
    ramp = 0.5 * (1 + np.cos(t))  # 1 -> 0
    for i in range(overlap):
        mask[:, L.shape[1] - overlap + i] = ramp[i]
    mask3 = np.dstack([mask] * 3)
    out = canvas_l * mask3 + canvas_r * (1.0 - mask3)
    return np.clip(out, 0, 255).astype(np.uint8)


# -------------------- 保存黑线位置信息到JSON文件 --------------------
def save_blackline_positions(output_dir, blackline_data):
    """
    保存黑线位置信息到JSON文件
    """
    json_path = os.path.join(output_dir, "blackline_pos.json")
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(blackline_data, f, ensure_ascii=False, indent=2)
        logger.info(f"黑线位置信息已保存: {json_path}")
        return True
    except Exception as e:
        logger.error(f"保存黑线位置信息失败: {e}")
        return False


# -------------------- 主处理函数（检测可增强，拼接用原图，零色差） --------------------
def process_images(img1_path, img2_path, output_path, detect_use_exposure=True):
    """
    处理两张图像：
    - 检测阶段可对检测用图像做亮度/对比度增强（甚至曝光匹配），仅用于找黑线与左右判定；
    - 拼接阶段严格使用原图像素，不做任何曝光补偿，保证无色差；
    - 修复黑线坐标回原图的映射，seam 落在黑线上；
    - 新增：保存黑线位置信息到JSON文件。
    """
    for path in [img1_path, img2_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件 {path} 不存在")
    # 读取原始图像
    img1_orig = cv2.imread(img1_path)
    img2_orig = cv2.imread(img2_path)
    if img1_orig is None or img2_orig is None:
        raise ValueError("无法读取输入图像")
    logger.info(
        f"原始尺寸: img1={img1_orig.shape[1]}x{img1_orig.shape[0]}, img2={img2_orig.shape[1]}x{img2_orig.shape[0]}")
    # 0：先统一做边界修剪（仅用于检测），记录水平偏移用于回映射
    img1_trimmed, off1_x, _ = trim_uniform_borders_with_offset(img1_orig)
    img2_trimmed, off2_x, _ = trim_uniform_borders_with_offset(img2_orig)
    logger.info(f"边界修剪后: img1={img1_trimmed.shape[1]}x{img1_trimmed.shape[0]} (off_x={off1_x}), "
                f"img2={img2_trimmed.shape[1]}x{img2_trimmed.shape[0]} (off_x={off2_x})")
    # 1：垂直对齐（仅对检测输入做，水平不变）
    img1_aligned, img2_aligned = align_vertical_by_cotton_region(img1_trimmed, img2_trimmed)
    logger.info(f"垂直对齐后: img1={img1_aligned.shape[1]}x{img1_aligned.shape[0]}, "
                f"img2={img2_aligned.shape[1]}x{img2_aligned.shape[0]}")
    # 2：构造"检测用图像"（可做增强/曝光，仅用于检测）
    det1 = img1_aligned.copy()
    det2 = img2_aligned.copy()
    if detect_use_exposure:
        det1 = adjust_brightness_contrast(det1, brightness=20, contrast=20)
        det2 = adjust_brightness_contrast(det2, brightness=20, contrast=20)
        # 注意：增强只用于检测，不影响后续拼接所用的原图像素
    # 3：黑线检测（带边缘忽略）
    line_x1, line_width1 = find_vertical_line(det1, side='any', edge_margin_ratio=0.08)
    line_x2, line_width2 = find_vertical_line(det2, side='any', edge_margin_ratio=0.08)
    if line_x1 is None or line_x2 is None:
        logger.info("第一次检测失败，尝试增强检测方法...")
        if line_x1 is None:
            line_x1, line_width1 = find_line_multiscale(det1, side='any', edge_margin_ratio=0.08)
        if line_x2 is None:
            line_x2, line_width2 = find_line_multiscale(det2, side='any', edge_margin_ratio=0.08)
        if line_x1 is None:
            line_x1, line_width1 = find_line_by_edges_enhanced(det1)
        if line_x2 is None:
            line_x2, line_width2 = find_line_by_edges_enhanced(det2)
    logger.info(f"黑线检测(检测图): img1={line_x1} (宽={line_width1}), img2={line_x2} (宽={line_width2})")
    # 4：确定左右（基于用于检测的对齐图尺寸）
    left_info, right_info = determine_left_right_with_tags(
        img1_aligned, img2_aligned,
        line_x1, line_x2,
        img1_aligned.shape[1], img2_aligned.shape[1],
        line_width1, line_width2
    )
    left_tag, _, l_x, l_w = left_info
    right_tag, _, r_x, r_w = right_info

    # 5：将检测到的 x 映射回各自"原图坐标系"（加上修剪水平偏移）
    def tag_to_original_and_offset(tag):
        if tag.startswith("img1"):
            return img1_orig, off1_x
        else:
            return img2_orig, off2_x

    left_orig, left_offset_x = tag_to_original_and_offset(left_tag)
    right_orig, right_offset_x = tag_to_original_and_offset(right_tag)
    if l_x is not None:
        l_x_orig = int(left_offset_x + l_x)
        l_w_orig = int(l_w) if l_w else 0
    else:
        l_x_orig = left_orig.shape[1] // 2
        l_w_orig = 0
    if r_x is not None:
        r_x_orig = int(right_offset_x + r_x)
        r_w_orig = int(r_w) if r_w else 0
    else:
        r_x_orig = right_orig.shape[1] // 2
        r_w_orig = 0

    # 新增：保存黑线位置信息到JSON文件
    blackline_data = {
        "left_img": "image1.jpg" if left_tag.startswith("img1") else "image2.jpg",
        "left_x": l_x_orig,
        "left_w": l_w_orig,
        "right_img": "image1.jpg" if right_tag.startswith("img1") else "image2.jpg",
        "right_x": r_x_orig,
        "right_w": r_w_orig,
        "detection_info": {
            "img1_detected_x": line_x1,
            "img1_detected_w": line_width1,
            "img2_detected_x": line_x2,
            "img2_detected_w": line_width2,
            "left_tag": left_tag,
            "right_tag": right_tag
        }
    }

    output_dir = os.path.dirname(output_path)
    save_blackline_positions(output_dir, blackline_data)

    # 6：用原图进行裁剪（最终 seam 落在黑线上）
    left_end = max(l_x_orig + l_w_orig, 150)
    left_end = min(left_end, left_orig.shape[1] - 50)  # 安全边界
    right_start = max(r_x_orig, 50)
    processed_left = left_orig[:, :left_end]
    processed_right = right_orig[:, right_start:]
    # fallback 保障宽度
    if processed_left.shape[1] < 30:
        processed_left = left_orig[:, :left_orig.shape[1] // 2]
    if processed_right.shape[1] < 30:
        processed_right = right_orig[:, right_orig.shape[1] // 2:]
    logger.info(f"裁剪(原图坐标): left_end={left_end}, right_start={right_start}")
    logger.info(f"裁剪后尺寸: left={processed_left.shape[1]}x{processed_left.shape[0]}, "
                f"right={processed_right.shape[1]}x{processed_right.shape[0]}")
    # 7：融合（不做曝光补偿，避免色差）
    h, w_left = processed_left.shape[:2]
    w_right = processed_right.shape[1]
    overlap = int(0.05 * min(w_left, w_right))
    overlap = int(np.clip(overlap, 32, 96))
    merged = cosine_feather_blend(processed_left, processed_right, overlap)
    # 8：保存结果
    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, merged, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info(f"保存: {output_path}")
    # 9：调试图：绿色竖线标出拼接 seam
    debug_img = merged.copy()
    cv2.line(debug_img, (processed_left.shape[1], 0), (processed_left.shape[1], debug_img.shape[0]), (0, 255, 0), 2)
    debug_path = output_path.replace("merged_result.jpg", "merged_debug.jpg")
    cv2.imwrite(debug_path, debug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info(f"调试图: {debug_path}")
    # 10：黑线检测调试图（对齐后的检测输入）
    debug1 = img1_aligned.copy()
    debug2 = img2_aligned.copy()
    if line_x1 is not None:
        cv2.line(debug1, (line_x1, 0), (line_x1, debug1.shape[0]), (0, 0, 255), 2)
        cv2.line(debug1, (max(0, line_x1 - (line_width1 or 0) // 2), 50),
                 (min(debug1.shape[1] - 1, line_x1 + (line_width1 or 0) // 2), 50), (0, 255, 0), 3)
    if line_x2 is not None:
        cv2.line(debug2, (line_x2, 0), (line_x2, debug2.shape[0]), (0, 0, 255), 2)
        cv2.line(debug2, (max(0, line_x2 - (line_width2 or 0) // 2), 50),
                 (min(debug2.shape[1] - 1, line_x2 + (line_width2 or 0) // 2), 50), (0, 255, 0), 3)
    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img1.jpg"), debug1, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img2.jpg"), debug2, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return True


# -------------------- 批量处理 --------------------
def batch_process_folders(root_folder):
    if not os.path.exists(root_folder):
        raise FileNotFoundError(f"{root_folder} 不存在")
    subfolders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f))]
    valid_folders = sorted([f for f in subfolders if f.isdigit() and 1 <= int(f) <= 32], key=int)
    for folder in valid_folders:
        folder_path = os.path.join(root_folder, folder)
        logger.info(f"{folder_path}")
        img1_path = os.path.join(folder_path, "image1.jpg")
        img2_path = os.path.join(folder_path, "image2.jpg")
        output_path = os.path.join(folder_path, "merged_result.jpg")
        exists_both = True
        for p in [img1_path, img2_path]:
            if not os.path.exists(p):
                logger.warning(f"{p} 不存在")
                exists_both = False
        if not exists_both:
            continue
        try:
            success = process_images(img1_path, img2_path, output_path, detect_use_exposure=True)
            if success:
                logger.info("成功")
            else:
                logger.error("失败")
        except Exception as e:
            logger.error(f"错误: {e}")


# -------------------- 入口 --------------------
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    zu_folder = os.path.join(current_dir, "zu")
    try:
        logger.info("开始处理...")
        batch_process_folders(zu_folder)
        logger.info("完成！")
    except Exception as e:
        logger.exception("失败")