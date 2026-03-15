import cv2
import numpy as np
import os
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def process_images(img1_path, img2_path, output_path):
    """
    处理两张图像，自动识别左右，对齐，裁剪黑线，融合
    修复：上下对齐错位、图像拉伸问题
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

    def find_vertical_line(image, side='any'):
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

        projection = np.sum(vertical, axis=0) / 255
        projection_smooth = cv2.GaussianBlur(projection, (51, 1), 0)
        # ==============================
        # 改动：中间区域搜索
        img_width = image.shape[1]
        left_ignore = int(img_width * 0.05)  # 忽略最左5%，实际可调
        right_ignore = int(img_width * 0.05)
        proj_range = np.zeros_like(projection_smooth, dtype=bool)
        proj_range[left_ignore:img_width - right_ignore] = True
        projection_smooth[~proj_range] = 0  # 屏蔽两侧
        # ==============================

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
        if side == 'right':
            clusters = [c for c in clusters if np.mean(c) > img_width * 0.6]
        elif side == 'left':
            clusters = [c for c in clusters if np.mean(c) < img_width * 0.4]

        if not clusters:
            return None, None

        best = max(clusters, key=lambda c: np.sum(projection_smooth[c]))
        x = int(np.median(best))
        w = len(best)
        return x, w

    def align_vertical_by_cotton_region(img1, img2):
        """
        基于棉花起始行对齐：找到图像中从上往下第一个亮区（棉花开始）
        然后上下移动图像对齐该行
        """
        def get_cotton_start_row(img, top_check=300):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # 每行平均亮度
            row_avg = np.mean(gray[:top_check], axis=1)
            # 找第一个明显变亮的行（导数突增）
            grad = np.gradient(row_avg)
            bright_start = np.where(grad > 20)[0]  # 亮度上升快
            if len(bright_start) > 0:
                return bright_start[0]
            else:
                return top_check // 2

        start1 = get_cotton_start_row(img1)
        start2 = get_cotton_start_row(img2)
        dy = start1 - start2  # img2 需要移动 dy 像素

        if dy > 0:
            # img2 下移：上方补黑
            pad = np.zeros((dy, img2.shape[1], 3), dtype=np.uint8)
            aligned_img2 = np.vstack([pad, img2])
        elif dy < 0:
            # img2 上移：裁掉前 |dy| 行
            dy_abs = abs(dy)
            if dy_abs >= img2.shape[0]:
                dy_abs = img2.shape[0] - 1
            aligned_img2 = img2[dy_abs:]
        else:
            aligned_img2 = img2

        # img1 保持不动
        return img1, aligned_img2

    def determine_left_right(img1, img2, lx1, lx2, w1, w2, lw1, lw2):
        """
        根据黑线到左右边界的距离判断图像角色：
        - 黑线靠近右侧（到右边界距离小）→ 是左图
        - 黑线靠近左侧（到左边界距离小）→ 是右图
        """
        # 如果两个都没检测到黑线
        if lx1 is None and lx2 is None:
            logger.warning("未检测到黑线，按默认顺序")
            return img1, img2, lx1, lw1, lx2, lw2

        # 计算每张图黑线到左右边界的距离
        left_margin1 = lx1 if lx1 is not None else 9999
        right_margin1 = w1 - (lx1 + lw1) if lx1 is not None else 9999  # 使用传入的 lw1

        left_margin2 = lx2 if lx2 is not None else 9999
        right_margin2 = w2 - (lx2 + lw2) if lx2 is not None else 9999  # 使用传入的 lw2

        logger.info(f"img1: line_x={lx1}, left_margin={left_margin1:.1f}, right_margin={right_margin1:.1f}")
        logger.info(f"img2: line_x={lx2}, left_margin={left_margin2:.1f}, right_margin={right_margin2:.1f}")

        # 判断 img1 是否更可能是左图：黑线靠近右边（右边界距离小）
        is_img1_left = right_margin1 < left_margin1 and right_margin1 <= right_margin2 and right_margin1 < 500
        is_img2_left = right_margin2 < left_margin2 and right_margin2 <= right_margin1 and right_margin2 < 500

        if is_img1_left and not is_img2_left:
            logger.info("角色判定: img1=左, img2=右")
            return img1, img2, lx1, lw1, lx2, lw2
        elif is_img2_left and not is_img1_left:
            logger.info(" 角色判定: img1=右, img2=左")
            return img2, img1, lx2, lw2, lx1, lw1
        else:
            # 模糊情况：选黑线中心更靠右的作为左图
            cx1 = lx1 + lw1 / 2 if lx1 is not None else -1
            cx2 = lx2 + lw2 / 2 if lx2 is not None else -1
            if cx1 > cx2:
                logger.info("位置模糊，按中心判定: img1=左, img2=右")
                return img1, img2, lx1, lw1, lx2, lw2
            else:
                logger.info("位置模糊，按中心判定: img2=左, img1=右")
                return img2, img1, lx2, lw2, lx1, lw1

    # === 步骤1：先做垂直对齐（关键！）===
    img1_aligned, img2_aligned = align_vertical_by_cotton_region(img1, img2)
    logger.info(f"垂直对齐后: img1={img1_aligned.shape[1]}x{img1_aligned.shape[0]}, "
                f"img2={img2_aligned.shape[1]}x{img2_aligned.shape[0]}")

    # === 步骤2：检测黑线 ===
    line_x1, line_width1 = find_vertical_line(img1_aligned, side='any')
    line_x2, line_width2 = find_vertical_line(img2_aligned, side='any')

    logger.info(f"黑线检测: img1={line_x1}, img2={line_x2}")

    # === 步骤3：确定左右 ===
    w1_a, w2_a = img1_aligned.shape[1], img2_aligned.shape[1]
    left_img, right_img, left_x, left_w, right_x, right_w = determine_left_right(
        img1_aligned, img2_aligned, line_x1, line_x2, w1_a, w2_a, line_width1, line_width2
    )

    # === 步骤4：裁剪（不改变高度）===
    # 左图：保留黑线左侧
    if left_x is not None and left_w is not None:
        left_end = max(left_x + left_w, 150)  # 包含整条黑线
    else:
        left_end = left_img.shape[1] // 2
    left_end = min(left_end, left_img.shape[1] - 50)  # 安全边界
    processed_left = left_img[:, :left_end]

    # 右图：从黑线左侧开始（也包含黑线）
    if right_x is not None and right_w is not None:
        # 从黑线终点之后1像素开始，防止重影
        right_start = right_x + right_w
        right_start = min(right_start, right_img.shape[1] - 1)
    else:
        right_start = right_img.shape[1] // 2
    processed_right = right_img[:, right_start:]

    # fallback
    if processed_left.shape[1] < 30:
        processed_left = left_img[:, :left_img.shape[1] // 2]
    if processed_right.shape[1] < 30:
        processed_right = right_img[:, right_img.shape[1] // 2:]

    # === 步骤5：统一高度 ——  改为 padding 而非 resize ===
    h_left = processed_left.shape[0]
    h_right = processed_right.shape[0]
    target_height = max(h_left, h_right)

    def pad_to_height(img, target_h, mode='bottom'):
        h, w = img.shape[:2]
        if h >= target_h:
            return img
        pad_h = target_h - h
        if mode == 'bottom':
            pad = np.zeros((pad_h, w, 3), dtype=np.uint8)
            return np.vstack([img, pad])
        elif mode == 'top':
            pad = np.zeros((pad_h, w, 3), dtype=np.uint8)
            return np.vstack([pad, img])
        else:  # center
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            top_pad = np.zeros((pad_top, w, 3), dtype=np.uint8)
            bottom_pad = np.zeros((pad_bottom, w, 3), dtype=np.uint8)
            return np.vstack([top_pad, img, bottom_pad])

    # 补齐较短图像（下方补黑）
    if h_left < target_height:
        processed_left = pad_to_height(processed_left, target_height, mode='bottom')
    if h_right < target_height:
        processed_right = pad_to_height(processed_right, target_height, mode='bottom')

    logger.info(f"Padding后: left={processed_left.shape[1]}x{processed_left.shape[0]}, "
                f"right={processed_right.shape[1]}x{processed_right.shape[0]}")

    # === 步骤6：融合 ===
    overlap = min(30, processed_left.shape[1], processed_right.shape[1])
    h, w_left = processed_left.shape[:2]
    w_right = processed_right.shape[1]

    def linear_blend(l, r, ov):
        total_w = l.shape[1] + r.shape[1] - ov
        out = np.zeros((h, total_w, 3), dtype=np.uint8)
        out[:, :l.shape[1]] = l
        for i in range(ov):
            alpha = i / ov
            out[:, l.shape[1] - ov + i] = (
                (1 - alpha) * l[:, l.shape[1] - ov + i].astype(np.float32) +
                alpha * r[:, i].astype(np.float32)
            ).astype(np.uint8)
        out[:, l.shape[1]:] = r[:, ov:]
        return out

    try:
        merged = linear_blend(processed_left, processed_right, overlap)
    except Exception as e:
        logger.error(f"融合失败，使用直接拼接: {e}")
        merged = np.hstack([processed_left, processed_right])

    # === 步骤7：保存结果 ===
    cv2.imwrite(output_path, merged)
    logger.info(f"保存: {output_path}")

    # Debug 输出
    debug_img = merged.copy()
    cv2.line(debug_img, (w_left, 0), (w_left, debug_img.shape[0]), (0, 255, 0), 2)
    debug_path = output_path.replace("merged_result.jpg", "merged_debug.jpg")
    cv2.imwrite(debug_path, debug_img)
    logger.info(f"调试图: {debug_path}")

    # 黑线检测图
    debug1 = img1_aligned.copy()
    debug2 = img2_aligned.copy()
    if line_x1 is not None:
        cv2.line(debug1, (line_x1, 0), (line_x1, debug1.shape[0]), (0, 0, 255), 2)
    if line_x2 is not None:
        cv2.line(debug2, (line_x2, 0), (line_x2, debug2.shape[0]), (0, 0, 255), 2)
    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img1.jpg"), debug1)
    cv2.imwrite(output_path.replace("merged_result.jpg", "debug_img2.jpg"), debug2)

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

        for p in [img1_path, img2_path]:
            if not os.path.exists(p):
                logger.warning(f" {p} 不存在")
                continue

        try:
            success = process_images(img1_path, img2_path, output_path)
            if success:
                logger.info(f"成功")
            else:
                logger.error(f"失败")
        except Exception as e:
            logger.error(f" 错误: {e}")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    zu_folder = os.path.join(current_dir, "zu")

    try:
        logger.info("开始处理...")
        batch_process_folders(zu_folder)
        logger.info("完成！")
    except Exception as e:
        logger.exception("失败")