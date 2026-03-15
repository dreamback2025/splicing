import cv2
import numpy as np
import os
import logging
from scipy import stats

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# -------------------- 边界修剪 --------------------
def trim_uniform_borders(img, max_border_ratio=0.12, strip=10, std_thresh=6.0, low_mean=15, high_mean=240):
    """
    去除四周低方差的纯色边界（黑边/白边等）。
    - max_border_ratio: 最多修剪的比例上限，防止过裁（默认最多裁掉宽/高的12%）
    - strip: 每次向内检测的条带宽度
    - std_thresh: 条带的像素标准差阈值（低于此视为近似纯色）
    - low_mean/high_mean: 条带均值接近这两个极值之一时视为纯色边（黑/白）
    """
    h, w = img.shape[:2]
    max_left = min(int(w * max_border_ratio), w // 3)
    max_right = w - max_left
    max_top = min(int(h * max_border_ratio), h // 3)
    max_bottom = h - max_top
    # 若图太小直接返回
    if h < 50 or w < 50:
        return img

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
        return img
    return cropped


# -------------------- 亮度对比度调整 --------------------
def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """
    调整图像亮度和对比度
    """
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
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


# -------------------- 细线检测优化 --------------------
def find_vertical_line_enhanced(image, side='any', edge_margin_ratio=0.08):
    """
    专门优化用于检测细黑线的函数
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. 使用更精细的对比度增强
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # 更小的网格大小
    enhanced = clahe.apply(gray)

    # 2. 应用轻微的高斯模糊减少噪声但保持细节
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 3. 使用更敏感的自适应阈值参数
    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 4  # 减小块大小，增加常数
    )

    # 4. 专门针对细线的形态学操作
    # 使用更窄的垂直线核
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))  # 高度增加，宽度保持1

    # 5. 直接使用垂直线检测，跳过水平线去除（细线容易被误删）
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    # 6. 轻微膨胀以连接可能的断线
    vertical = cv2.dilate(vertical, v_kernel, iterations=1)

    # 7. 投影分析 - 降低峰值阈值以适应细线
    projection = np.sum(vertical, axis=0).astype(np.float32) / 255.0

    # 使用更平滑的高斯核
    projection_smooth = cv2.GaussianBlur(projection.reshape(1, -1), (21, 1), 0).ravel()

    if np.max(projection_smooth) < 2:  # 进一步降低阈值
        return None, None

    # 动态阈值 - 基于图像宽度和最大峰值
    peak_threshold = max(1.5, np.max(projection_smooth) * 0.25)  # 更低的比例阈值
    peaks = np.where(projection_smooth > peak_threshold)[0]

    if len(peaks) == 0:
        return None, None

    # 更宽松的聚类条件以适应细线
    clusters = []
    curr = [peaks[0]]
    for i in range(1, len(peaks)):
        if peaks[i] - curr[-1] < 15:  # 减小聚类距离
            curr.append(peaks[i])
        else:
            if len(curr) >= 3:  # 只保留足够长的簇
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

    # 选择能量最大的簇
    best = max(valid_clusters, key=lambda c: np.sum(projection_smooth[c]))
    x = int(np.median(best))
    w = len(best)

    # 对于细线，宽度可能被低估，进行适当调整
    w_adjusted = max(3, min(w * 2, 20))  # 适当增加宽度估计

    return x, w_adjusted


# -------------------- 边缘检测备用方法 --------------------
def find_line_by_edges_enhanced(image):
    """
    增强的边缘检测方法，专门针对细线
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 使用更敏感的Canny参数
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)

    # 使用霍夫变换检测垂直线，降低阈值
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,  # 更精细的角度分辨率
        threshold=50,  # 降低阈值
        minLineLength=image.shape[0] * 0.5,  # 要求更长的线
        maxLineGap=20
    )

    if lines is None:
        return None, None

    # 找出最显著的垂直线
    vertical_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(x1 - x2) < 3:  # 更严格的垂直线条件
            vertical_lines.append((x1, y1, x2, y2))

    if not vertical_lines:
        return None, None

    # 计算所有垂直线x坐标的中值
    x_coords = [x for line in vertical_lines for x in (line[0], line[2])]

    # 使用核密度估计找到最密集的x坐标区域
    kde = stats.gaussian_kde(x_coords)
    x_range = np.linspace(min(x_coords), max(x_coords), 100)
    densities = kde(x_range)
    peak_x = x_range[np.argmax(densities)]

    # 计算线宽（基于x坐标的标准差）
    near_peak = [x for x in x_coords if abs(x - peak_x) < 10]
    if not near_peak:
        return None, None

    line_width = int(np.std(near_peak) * 2)
    line_width = max(3, min(line_width, 15))  # 限制线宽范围

    return int(peak_x), line_width


# -------------------- 多尺度检测方法 --------------------
def find_line_multiscale(image, side='any', edge_margin_ratio=0.08):
    """
    多尺度黑线检测，提高对细线的敏感性
    """
    results = []

    # 在不同尺度下检测
    scales = [1.0, 0.8, 1.2]  # 原始尺度，缩小，放大

    for scale in scales:
        if scale != 1.0:
            # 缩放图像
            h, w = image.shape[:2]
            new_w = int(w * scale)
            new_h = int(h * scale)
            scaled_img = cv2.resize(image, (new_w, new_h))
        else:
            scaled_img = image

        # 使用基本检测方法
        x, w = find_vertical_line_enhanced(scaled_img, side, edge_margin_ratio)

        if x is not None:
            # 缩放回原始坐标
            if scale != 1.0:
                x = int(x / scale)
                w = int(w / scale)
            results.append((x, w))

    # 如果有多个结果，选择最一致的一个
    if not results:
        return None, None

    # 计算所有检测到的x坐标的中值
    x_values = [r[0] for r in results]
    median_x = np.median(x_values)

    # 选择最接近中值的结果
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
    # 用高斯平滑（1xW），再展平回1D
    projection_smooth = cv2.GaussianBlur(projection.reshape(1, -1), (51, 1), 0).ravel()
    if np.max(projection_smooth) < 5:
        return None, None
    peak_threshold = np.max(projection_smooth) * 0.5
    peaks = np.where(projection_smooth > peak_threshold)[0]
    if len(peaks) == 0:
        return None, None
    # 聚类相邻列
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
    # 左右边缘忽略区间
    margin = max(int(img_width * edge_margin_ratio), 80)
    valid_clusters = []
    for c in clusters:
        cx = int(np.mean(c))
        # 避免离左右边界太近
        if cx < margin or cx > (img_width - margin):
            continue
        valid_clusters.append(c)
    if side == 'right':
        valid_clusters = [c for c in valid_clusters if np.mean(c) > img_width * 0.6]
    elif side == 'left':
        valid_clusters = [c for c in valid_clusters if np.mean(c) < img_width * 0.4]
    if not valid_clusters:
        return None, None
    # 选能量最大的簇
    best = max(valid_clusters, key=lambda c: np.sum(projection_smooth[c]))
    x = int(np.median(best))
    w = len(best)
    return x, w


# -------------------- 主处理函数 --------------------
def process_images(img1_path, img2_path, output_path):
    """
    处理两张图像，自动识别左右，对齐，裁剪黑线，融合
    额外增强：
    - 去除边界，避免把边界检测为黑线
    - 黑线检测禁止贴边（左右边界各保留一定安全距离）
    - 曝光匹配 + 余弦羽化，减少拼接痕迹
    """
    for path in [img1_path, img2_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件 {path} 不存在")
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None:
        raise ValueError(f"无法读取图像 {img1_path}")
    if img2 is None:
        raise ValueError(f"无法读取图像 {img2_path}")
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    logger.info(f"原始尺寸: img1={w1}x{h1}, img2={w2}x{h2}")
    # 0：先统一做边界修剪，避免边界误检为黑线
    img1 = trim_uniform_borders(img1)
    img2 = trim_uniform_borders(img2)
    logger.info(f"边界修剪后: img1={img1.shape[1]}x{img1.shape[0]}, img2={img2.shape[1]}x{img2.shape[0]}")

    # 1：垂直对齐
    def align_vertical_by_cotton_region(img1, img2):
        """
        基于棉花起始行对齐：找到图像中从上往下第一个亮区（棉花开始）
        然后上下移动图像对齐该行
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

    # 2：黑线检测，加入左右边缘忽略
    def determine_left_right(img1, img2, lx1, lx2, w1, w2, lw1, lw2):
        """
        根据黑线到左右边界的距离判断图像角色
        """
        if lx1 is None and lx2 is None:
            logger.warning("未检测到黑线，按默认顺序")
            return img1, img2, lx1, lw1 if lw1 else 0, lx2, lw2 if lw2 else 0
        left_margin1 = lx1 if lx1 is not None else 9999
        right_margin1 = w1 - (lx1 + (lw1 or 0)) if lx1 is not None else 9999
        left_margin2 = lx2 if lx2 is not None else 9999
        right_margin2 = w2 - (lx2 + (lw2 or 0)) if lx2 is not None else 9999
        logger.info(f"img1: line_x={lx1}, left_margin={left_margin1:.1f}, right_margin={right_margin1:.1f}")
        logger.info(f"img2: line_x={lx2}, left_margin={left_margin2:.1f}, right_margin={right_margin2:.1f}")
        is_img1_left = right_margin1 < left_margin1 and right_margin1 <= right_margin2 and right_margin1 < 500
        is_img2_left = right_margin2 < left_margin2 and right_margin2 <= right_margin1 and right_margin2 < 500
        if is_img1_left and not is_img2_left:
            logger.info("角色判定: img1=左, img2=右")
            return img1, img2, lx1, lw1 or 0, lx2, lw2 or 0
        elif is_img2_left and not is_img1_left:
            logger.info("角色判定: img1=右, img2=左")
            return img2, img1, lx2, lw2 or 0, lx1, lw1 or 0
        else:
            cx1 = lx1 + (lw1 or 0) / 2 if lx1 is not None else -1
            cx2 = lx2 + (lw2 or 0) / 2 if lx2 is not None else -1
            if cx1 > cx2:
                logger.info("位置模糊，按中心判定: img1=左, img2=右")
                return img1, img2, lx1, lw1 or 0, lx2, lw2 or 0
            else:
                logger.info("位置模糊，按中心判定: img2=左, img1=右")
                return img2, img1, lx2, lw2 or 0, lx1, lw1 or 0

    # 1：先做垂直对齐
    img1_aligned, img2_aligned = align_vertical_by_cotton_region(img1, img2)
    logger.info(f"垂直对齐后: img1={img1_aligned.shape[1]}x{img1_aligned.shape[0]}, "
                f"img2={img2_aligned.shape[1]}x{img2_aligned.shape[0]}")

    # 2：检测黑线（带边缘忽略）
    # 第一次尝试：使用原始检测方法
    line_x1, line_width1 = find_vertical_line(img1_aligned, side='any', edge_margin_ratio=0.08)
    line_x2, line_width2 = find_vertical_line(img2_aligned, side='any', edge_margin_ratio=0.08)

    # 第二次尝试：如果第一次检测失败，使用增强方法
    if line_x1 is None or line_x2 is None:
        logger.info("第一次检测失败，尝试增强检测方法...")
        # 增强图像对比度
        img1_enhanced = adjust_brightness_contrast(img1_aligned, brightness=20, contrast=20)
        img2_enhanced = adjust_brightness_contrast(img2_aligned, brightness=20, contrast=20)

        # 使用多尺度检测
        if line_x1 is None:
            line_x1, line_width1 = find_line_multiscale(img1_enhanced, side='any', edge_margin_ratio=0.08)
        if line_x2 is None:
            line_x2, line_width2 = find_line_multiscale(img2_enhanced, side='any', edge_margin_ratio=0.08)

        # 第三次尝试：如果还是失败，使用边缘检测
        if line_x1 is None:
            line_x1, line_width1 = find_line_by_edges_enhanced(img1_enhanced)
        if line_x2 is None:
            line_x2, line_width2 = find_line_by_edges_enhanced(img2_enhanced)

    logger.info(f"黑线检测: img1={line_x1} (宽度={line_width1}), img2={line_x2} (宽度={line_width2})")

    # 3：确定左右
    w1_a, w2_a = img1_aligned.shape[1], img2_aligned.shape[1]
    left_img, right_img, left_x, left_w, right_x, right_w = determine_left_right(
        img1_aligned, img2_aligned, line_x1, line_x2, w1_a, w2_a, line_width1, line_width2
    )

    # 4：裁剪（不改变高度）
    # 左图：保留黑线左侧（包含整条黑线），若无黑线则取一半
    if left_x is not None and left_w is not None:
        left_end = max(left_x + left_w, 150)
    else:
        left_end = left_img.shape[1] // 2
    left_end = min(left_end, left_img.shape[1] - 50)  # 安全边界
    processed_left = left_img[:, :left_end]

    # 右图：从黑线起点开始，若无黑线则取右半
    if right_x is not None:
        right_start = max(right_x, 50)
    else:
        right_start = right_img.shape[1] // 2
    processed_right = right_img[:, right_start:]

    # fallback
    if processed_left.shape[1] < 30:
        processed_left = left_img[:, :left_img.shape[1] // 2]
    if processed_right.shape[1] < 30:
        processed_right = right_img[:, right_img.shape[1] // 2:]

    # 5：统一高度（padding）
    h_left = processed_left.shape[0]
    h_right = processed_right.shape[0]
    target_height = max(h_left, h_right)

    def pad_to_height(img, target_h, mode='bottom'):
        h, w = img.shape[:2]
        if h >= target_h:
            return img
        pad_h = target_h - h
        pad = np.zeros((pad_h, w, 3), dtype=np.uint8)
        if mode == 'bottom':
            return np.vstack([img, pad])
        elif mode == 'top':
            return np.vstack([pad, img])
        else:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            top_pad = np.zeros((pad_top, w, 3), dtype=np.uint8)
            bottom_pad = np.zeros((pad_bottom, w, 3), dtype=np.uint8)
            return np.vstack([top_pad, img, bottom_pad])

    if h_left < target_height:
        processed_left = pad_to_height(processed_left, target_height, mode='bottom')
    if h_right < target_height:
        processed_right = pad_to_height(processed_right, target_height, mode='bottom')

    logger.info(f"Padding后: left={processed_left.shape[1]}x{processed_left.shape[0]}, "
                f"right={processed_right.shape[1]}x{processed_right.shape[0]}")

    # 6：融合（曝光匹配 + 余弦羽化）
    h, w_left = processed_left.shape[:2]
    w_right = processed_right.shape[1]
    # 动态重叠：不宜过大，避免"AI感"的光滑不自然；也不宜太小，避免缝隙明显
    overlap = int(0.05 * min(w_left, w_right))
    overlap = int(np.clip(overlap, 32, 96))

    def exposure_compensate_and_blend(l, r, ov):
        total_w = l.shape[1] + r.shape[1] - ov
        canvas_l = np.zeros((h, total_w, 3), dtype=np.float32)
        canvas_r = np.zeros((h, total_w, 3), dtype=np.float32)
        canvas_l[:, :l.shape[1]] = l.astype(np.float32)
        canvas_r[:, l.shape[1] - ov:] = r.astype(np.float32)
        # 重叠区域索引
        l_overlap = canvas_l[:, l.shape[1] - ov:l.shape[1]]
        r_overlap = canvas_r[:, l.shape[1] - ov:l.shape[1]]
        # 曝光/色阶匹配（只对右侧进行增益/偏置）
        eps = 1e-6
        for c in range(3):
            mean_l = float(l_overlap[:, :, c].mean())
            mean_r = float(r_overlap[:, :, c].mean())
            std_l = float(l_overlap[:, :, c].std())
            std_r = float(r_overlap[:, :, c].std())
            # 使用简单线性校正 r' = a*r + b
            a = (std_l + eps) / (std_r + eps) if std_r > 1.0 else 1.0
            b = mean_l - a * mean_r
            canvas_r[:, :, c] = a * canvas_r[:, :, c] + b
        # 余弦羽化（更自然，避免线性带来的"直觉不自然"）
        mask = np.zeros((h, total_w), dtype=np.float32)
        mask[:, :l.shape[1] - ov] = 1.0
        # overlap 内从1->0的余弦下降
        t = np.linspace(0, np.pi, ov, endpoint=True, dtype=np.float32)
        ramp = 0.5 * (1 + np.cos(t))  # cos(pi)= -1 => 0; cos(0)=1 => 1 但我们要从1->0，用这个顺序
        # 我们需要从 1 -> 0：ramp 正好 [1..0]
        for i in range(ov):
            mask[:, l.shape[1] - ov + i] = ramp[i]
        # 3通道扩展
        mask3 = np.dstack([mask] * 3)
        out = canvas_l * mask3 + canvas_r * (1.0 - mask3)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out

    try:
        merged = exposure_compensate_and_blend(processed_left, processed_right, overlap)
    except Exception as e:
        logger.error(f"融合失败，使用直接拼接: {e}")
        merged = np.hstack([processed_left, processed_right])

    # 7：保存结果（高质量JPEG，减少压缩痕迹）
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, merged, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info(f"保存: {output_path}")

    # Debug 输出
    debug_img = merged.copy()
    cv2.line(debug_img, (w_left, 0), (w_left, debug_img.shape[0]), (0, 255, 0), 2)
    debug_path = output_path.replace("merged_result.jpg", "merged_debug.jpg")
    cv2.imwrite(debug_path, debug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info(f"调试图: {debug_path}")

    # 黑线检测图（对齐后的图）
    debug1 = img1_aligned.copy()
    debug2 = img2_aligned.copy()
    if line_x1 is not None:
        cv2.line(debug1, (line_x1, 0), (line_x1, debug1.shape[0]), (0, 0, 255), 2)
        # 标记线宽
        cv2.line(debug1, (line_x1 - line_width1 // 2, 50), (line_x1 + line_width1 // 2, 50), (0, 255, 0), 3)
    if line_x2 is not None:
        cv2.line(debug2, (line_x2, 0), (line_x2, debug2.shape[0]), (0, 0, 255), 2)
        cv2.line(debug2, (line_x2 - line_width2 // 2, 50), (line_x2 + line_width2 // 2, 50), (0, 255, 0), 3)

    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img1.jpg"), debug1, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img2.jpg"), debug2, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    return True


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
            success = process_images(img1_path, img2_path, output_path)
            if success:
                logger.info("成功")
            else:
                logger.error("失败")
        except Exception as e:
            logger.error(f"错误: {e}")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    zu_folder = os.path.join(current_dir, "zu")
    try:
        logger.info("开始处理...")
        batch_process_folders(zu_folder)
        logger.info("完成！")
    except Exception as e:
        logger.exception("失败")