
import cv2
import numpy as np

# ========= 配置：禁止旋转与缩放，只允许平移 =========
FORCE_UNIT_SCALE = True        # 强制尺度=1（这里只用平移，无效但保留）
ALLOW_ROTATION = False         # 禁止旋转
USE_AFFINE_FALLBACK = False    # 禁止仿射兜底（防止剪切/旋转）

# 融合相关
USE_LINEAR_LIGHT = True        # 在线性光域做多带融合，减弱明暗台阶
GAIN_SIGMA_FRAC = 0.06         # 增益/偏置场平滑尺度（相对最大边）
WEIGHT_SIGMA_FRAC = 0.02       # 融合权重平滑尺度（相对最大边）
MIN_OVERLAP_PIXELS = 800       # 重叠区最小像素数
ERODE_OVERLAP_KERNEL = 0       # 0 表示启用自适应核；>0 则使用该固定像素大小
DETAIL_USE_EXPOSURE = False    # 如安装了 opencv-contrib，可改 True 使用 detail 曝光补偿
DETAIL_NUM_BANDS_BASE = 6

# ========= 预处理与特征 =========
def preprocess_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(g)

def make_feature_mask(gray):
    _, mask = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    return mask

def detect_and_match(img1_gray, img2_gray, mask1=None, mask2=None):
    good = []
    kp1 = kp2 = des1 = des2 = None
    try:
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1_gray, mask1)
        kp2, des2 = sift.detectAndCompute(img2_gray, mask2)
        if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
            raise RuntimeError("SIFT no features")
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=64)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        raw = matcher.knnMatch(des1, des2, k=2)
        if raw is None:
            raise RuntimeError("FLANN no matches")
        for r in raw:
            if r is None or len(r) < 2:
                continue
            m, n = r[0], r[1]
            if m.distance < 0.75 * n.distance:
                good.append(m)
    except Exception:
        orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8, edgeThreshold=15, fastThreshold=10)
        kp1, des1 = orb.detectAndCompute(img1_gray, mask1)
        kp2, des2 = orb.detectAndCompute(img2_gray, mask2)
        if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
            return None, None, None
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        raw = bf.knnMatch(des1, des2, k=2)
        if raw is None:
            return None, None, None
        for r in raw:
            if r is None or len(r) < 2:
                continue
            m, n = r[0], r[1]
            if m.distance < 0.85 * n.distance:
                good.append(m)
    if len(good) < 8:
        return None, None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return pts1, pts2, good

# ========= 仅平移估计（稳健） =========
def estimate_translation_only(ptsA, ptsB):
    M_aff, inliers = cv2.estimateAffinePartial2D(
        ptsB, ptsA, method=cv2.RANSAC,
        ransacReprojThreshold=3.0, maxIters=5000, confidence=0.995, refineIters=30
    )
    if M_aff is None:
        return None, 0
    mask = inliers.ravel().astype(bool) if inliers is not None else np.ones(len(ptsA), dtype=bool)
    if mask.sum() < 4:
        return None, int(mask.sum())
    diffs = ptsA[mask] - ptsB[mask]
    t_med = np.median(diffs, axis=0).astype(np.float32)
    M = np.array([[1.0, 0.0, t_med[0]],
                  [0.0, 1.0, t_med[1]]], dtype=np.float32)
    return M, int(mask.sum())

# ========= ECC 仅平移细化（同尺寸才执行） =========
def refine_with_ecc_translation_roi(warpedA_gray, warpedB_gray, overlap_mask):
    try:
        if warpedA_gray.shape != warpedB_gray.shape:
            return 0.0, 0.0
        if np.count_nonzero(overlap_mask) < MIN_OVERLAP_PIXELS:
            return 0.0, 0.0
        ys, xs = np.where(overlap_mask > 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        A = warpedA_gray[y0:y1, x0:x1].astype(np.float32) / 255.0
        B = warpedB_gray[y0:y1, x0:x1].astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, warp = cv2.findTransformECC(A, B, warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        return dx, dy
    except Exception:
        return 0.0, 0.0

def residual_shift_phasecorr_roi(warpedA_gray, warpedB_gray, overlap_mask):
    if warpedA_gray.shape != warpedB_gray.shape:
        return 0.0, 0.0
    if np.count_nonzero(overlap_mask) < MIN_OVERLAP_PIXELS:
        return 0.0, 0.0
    try:
        ys, xs = np.where(overlap_mask > 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        f1 = warpedA_gray[y0:y1, x0:x1].astype(np.float32)
        f2 = warpedB_gray[y0:y1, x0:x1].astype(np.float32)
        H, W = f1.shape
        m = (overlap_mask[y0:y1, x0:x1] > 0).astype(np.float32)
        win_y = np.hanning(H).astype(np.float32)
        win_x = np.hanning(W).astype(np.float32)
        window = np.outer(win_y, win_x)
        f1w = f1 * window * m
        f2w = f2 * window * m
        shift, resp = cv2.phaseCorrelate(f1w, f2w)
        if resp < 0.01:
            return 0.0, 0.0
        return float(shift[0]), float(shift[1])  # dx, dy：使 B 平移 shift 后更接近 A
    except cv2.error:
        return 0.0, 0.0

# ========= 画布与投影 =========
def compute_canvas_and_warp(imgA, imgB, M):
    h1, w1 = imgA.shape[:2]
    h2, w2 = imgB.shape[:2]
    corners_b = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    corners_bw = cv2.transform(corners_b, M).reshape(-1, 2)
    corners_a = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    all_pts = np.vstack([corners_bw, corners_a])
    xmin, ymin = np.floor(all_pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_pts.max(axis=0)).astype(int)
    tx, ty = -int(xmin), -int(ymin)
    W, H = int(xmax - xmin), int(ymax - ymin)
    M_shift = M.copy()
    M_shift[0, 2] += tx
    M_shift[1, 2] += ty
    warpedB = cv2.warpAffine(
        imgB, M_shift, (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE  # 减少黑边干扰（不影响掩码）
    )
    warpedA = np.zeros((H, W, 3), dtype=np.uint8)
    warpedA[ty:ty + h1, tx:tx + w1] = imgA
    maskA = np.zeros((H, W), dtype=np.uint8)
    maskA[ty:ty + h1, tx:tx + w1] = 255
    maskB = cv2.warpAffine(
        np.full((h2, w2), 255, dtype=np.uint8), M_shift, (W, H),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return warpedA, warpedB, maskA, maskB

def shift_image_and_mask(img, mask, dx, dy):
    H, W = img.shape[:2]
    M = np.array([[1.0, 0.0, dx],
                  [0.0, 1.0, dy]], dtype=np.float32)
    img2 = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask2 = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img2, mask2

# ========= sRGB/线性 =========
def to_linear(img_u8):
    f = img_u8.astype(np.float32) / 255.0
    return np.power(f, 2.2)

def to_srgb(img_lin):
    img_lin = np.clip(img_lin, 0.0, 1.0)
    srgb = np.power(img_lin, 1.0 / 2.2)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

# ========= 金字塔/多带 =========
def build_gaussian_pyramid(img, levels):
    gp = [img]
    for _ in range(levels):
        img = cv2.pyrDown(img)
        gp.append(img)
    return gp

def build_laplacian_pyramid(img, levels):
    gp = build_gaussian_pyramid(img, levels)
    lp = []
    for i in range(levels):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        L = gp[i].astype(np.float32) - up.astype(np.float32)
        lp.append(L)
    lp.append(gp[-1].astype(np.float32))
    return lp

def reconstruct_from_laplacian(lp):
    img = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        img = cv2.pyrUp(img, dstsize=(lp[i].shape[1], lp[i].shape[0]))
        img = img + lp[i]
    return img

def multiband_blend_float(imgA_f, imgB_f, weightB, levels=6):
    weightB = np.clip(weightB.astype(np.float32), 0.0, 1.0)
    weightB3 = np.dstack([weightB] * 3).astype(np.float32)
    levels = max(1, min(levels, 8))
    LA = build_laplacian_pyramid(imgA_f.astype(np.float32), levels)
    LB = build_laplacian_pyramid(imgB_f.astype(np.float32), levels)
    GW = build_gaussian_pyramid(weightB3, levels)
    LS = []
    for l in range(levels + 1):
        W = GW[l]
        LS.append(LA[l] * (1.0 - W) + LB[l] * W)
    result = reconstruct_from_laplacian(LS)
    return result

# ========= 平滑增益/偏置场（线性域） =========
def smooth_gain_bias_compensation(base_u8, attach_u8, overlap_mask, sigma_frac=GAIN_SIGMA_FRAC):
    H, W = base_u8.shape[:2]
    if np.count_nonzero(overlap_mask) < MIN_OVERLAP_PIXELS:
        return attach_u8.copy()
    base = to_linear(base_u8)
    att = to_linear(attach_u8)
    m = overlap_mask.astype(bool)
    sigma = max(7.0, float(sigma_frac) * max(H, W))
    g_map = np.ones((H, W, 3), np.float32)
    b_map = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        A = att[..., c]
        B = base[..., c]
        valid = m & (A > 1e-3) & (A < 1.0 - 1e-3) & (B > 1e-3) & (B < 1.0 - 1e-3)
        r = np.zeros_like(A, np.float32)
        r[valid] = B[valid] / np.maximum(A[valid], 1e-3)
        r = np.clip(r, 0.4, 2.5)
        w = np.zeros_like(A, np.float32); w[valid] = 1.0
        r_blur = cv2.GaussianBlur(r, (0, 0), sigma)
        w_blur = cv2.GaussianBlur(w, (0, 0), sigma) + 1e-6
        g = np.clip(r_blur / w_blur, 0.6, 1.8)
        g_map[..., c] = g
        resid = np.zeros_like(A, np.float32)
        resid[valid] = B[valid] - g[valid] * A[valid]
        resid_blur = cv2.GaussianBlur(resid, (0, 0), sigma)
        b = np.clip(resid_blur / w_blur, -0.25, 0.25)
        b_map[..., c] = b
    att_corr = np.clip(g_map * att + b_map, 0.0, 1.0)
    return to_srgb(att_corr)

# ========= detail 管线（可选） =========
def try_detail_pipeline(warpedA, warpedB, maskA, maskB):
    try:
        if not hasattr(cv2, 'detail'):
            return None
        corners = [(0, 0), (0, 0)]
        images = [warpedA.copy(), warpedB.copy()]
        masks = [maskA.copy(), maskB.copy()]
        if DETAIL_USE_EXPOSURE and hasattr(cv2.detail, 'ExposureCompensator_createDefault'):
            compensator = cv2.detail.ExposureCompensator_createDefault(
                cv2.detail.ExposureCompensator_CHANNELS_BLOCKS
            )
            compensator.feed(corners=corners, images=images, masks=masks)
            for i in range(2):
                compensator.apply(i, corners[i], images[i], masks[i])
        try:
            seam_finder = cv2.detail_GraphCutSeamFinder('COST_COLOR_GRAD')
        except Exception:
            seam_finder = cv2.detail_DpSeamFinder('COLOR_GRAD')
        images_f = [img.astype(np.float32) for img in images]
        masks_refined = [m.copy() for m in masks]
        seam_finder.find(images_f, corners, masks_refined)
        blender = cv2.detail_MultiBandBlender()
        longest = max(images[0].shape[0], images[0].shape[1], images[1].shape[0], images[1].shape[1])
        num_bands = max(DETAIL_NUM_BANDS_BASE, int(np.log2(longest)) - 3)
        blender.setNumBands(num_bands)
        sizes = [(images[0].shape[1], images[0].shape[0]), (images[1].shape[1], images[1].shape[0])]
        blender.prepare(corners, sizes)
        for i in range(2):
            blender.feed(images[i].astype(np.int16), masks_refined[i], corners[i])
        result_s16, result_mask = blender.blend(None, None)
        result = np.clip(result_s16, 0, 255).astype(np.uint8)
        if result_mask is not None:
            ys = np.any(result_mask > 0, axis=1)
            xs = np.any(result_mask > 0, axis=0)
            if ys.any() and xs.any():
                y_min, y_max = np.where(ys)[0][0], np.where(ys)[0][-1]
                x_min, x_max = np.where(xs)[0][0], np.where(xs)[0][-1]
                result = result[y_min:y_max + 1, x_min:x_max + 1]
        return result
    except Exception:
        return None

# ========= 回退融合（推荐） =========
def fallback_blend(warpedA, warpedB, maskA, maskB):
    H, W = warpedA.shape[:2]

    # 二值掩码（0/255）
    maskA_u8 = (maskA > 0).astype(np.uint8) * 255
    maskB_u8 = (maskB > 0).astype(np.uint8) * 255

    # 重叠与核心区域（可自适应核）
    overlap = ((maskA_u8 > 0) & (maskB_u8 > 0)).astype(np.uint8) * 255
    if ERODE_OVERLAP_KERNEL and ERODE_OVERLAP_KERNEL > 0:
        ksz = int(ERODE_OVERLAP_KERNEL)
    else:
        ksz = max(3, int(min(H, W) * 0.01))
    if ksz % 2 == 0:
        ksz += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    overlap_core = cv2.erode(overlap, kernel, iterations=1)

    # 1) 相位相关残差平移（在重叠区细化对齐）
    gA = cv2.cvtColor(warpedA, cv2.COLOR_BGR2GRAY)
    gB = cv2.cvtColor(warpedB, cv2.COLOR_BGR2GRAY)
    dx_pc, dy_pc = residual_shift_phasecorr_roi(gA, gB, overlap_core)
    if abs(dx_pc) > 0.01 or abs(dy_pc) > 0.01:
        warpedB, maskB_u8 = shift_image_and_mask(warpedB, maskB_u8, dx_pc, dy_pc)
        gB, _ = shift_image_and_mask(gB, maskB_u8, dx_pc, dy_pc)
        overlap = ((maskA_u8 > 0) & (maskB_u8 > 0)).astype(np.uint8) * 255
        overlap_core = cv2.erode(overlap, kernel, iterations=1)

    # 2) ECC 仅平移在重叠 ROI 上再次细化
    dx_ecc, dy_ecc = refine_with_ecc_translation_roi(gA, gB, overlap_core)
    if abs(dx_ecc) > 0.01 or abs(dy_ecc) > 0.01:
        warpedB, maskB_u8 = shift_image_and_mask(warpedB, maskB_u8, dx_ecc, dy_ecc)
        gB, _ = shift_image_and_mask(gB, maskB_u8, dx_ecc, dy_ecc)
        overlap = ((maskA_u8 > 0) & (maskB_u8 > 0)).astype(np.uint8) * 255
        overlap_core = cv2.erode(overlap, kernel, iterations=1)

    # 3) 线性域平滑增益/偏置补偿（降低明暗差）
    warpedB_corr = smooth_gain_bias_compensation(warpedA, warpedB, overlap_core, sigma_frac=GAIN_SIGMA_FRAC)

    # 4) 权重生成：距离变换 + 差异抑制(仅重叠) + 大尺度平滑(仅重叠)
    dt_A = cv2.distanceTransform(maskA_u8, cv2.DIST_L2, 3).astype(np.float32)
    dt_B = cv2.distanceTransform(maskB_u8, cv2.DIST_L2, 3).astype(np.float32)
    w_sum = dt_A + dt_B + 1e-6
    wB = dt_B / w_sum  # B 的权重

    onlyA = ((maskA_u8 > 0) & (maskB_u8 == 0))
    onlyB = ((maskB_u8 > 0) & (maskA_u8 == 0))
    overlap_bin = ((maskA_u8 > 0) & (maskB_u8 > 0))

    # 非重叠区硬权重，避免与黑背景混合
    wB[onlyA] = 0.0
    wB[onlyB] = 1.0

    # 仅在重叠区做差异抑制与大尺度平滑
    if np.count_nonzero(overlap_bin) > 0:
        diff = cv2.cvtColor(cv2.absdiff(warpedA, warpedB_corr), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = cv2.GaussianBlur(diff, (0, 0), 3.0)
        if diff.max() > 1e-3:
            d_norm = diff / (diff.max() + 1e-6)
            wB[overlap_bin] *= (1.0 - 0.5 * d_norm[overlap_bin])
        sigma_w = max(3.0, WEIGHT_SIGMA_FRAC * max(H, W))
        wB_blur = cv2.GaussianBlur(wB, (0, 0), sigma_w)
        wB[overlap_bin] = wB_blur[overlap_bin]

    wB = np.clip(wB, 0.0, 1.0)

    # 5) 多带融合（线性域）
    levels = max(6, min(8, int(np.log2(max(H, W))) - 3))
    if USE_LINEAR_LIGHT:
        A_lin = to_linear(warpedA)
        B_lin = to_linear(warpedB_corr)
        result_lin = multiband_blend_float(A_lin, B_lin, wB, levels=levels)
        result_lin = np.clip(result_lin, 0.0, 1.0)
        result = to_srgb(result_lin)
    else:
        A_f = warpedA.astype(np.float32) / 255.0
        B_f = warpedB_corr.astype(np.float32) / 255.0
        result_f = multiband_blend_float(A_f, B_f, wB, levels=levels)
        result = np.clip(result_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # 裁剪有效区域
    combined = ((maskA_u8 > 0) | (maskB_u8 > 0)).astype(np.uint8)
    ys = np.any(combined > 0, axis=1)
    xs = np.any(combined > 0, axis=0)
    if ys.any() and xs.any():
        y_min, y_max = np.where(ys)[0][0], np.where(ys)[0][-1]
        x_min, x_max = np.where(xs)[0][0], np.where(xs)[0][-1]
        result = result[y_min:y_max + 1, x_min:x_max + 1]
    return result

# ========= 单次拼接（B->A），严格无旋转/无缩放 =========
def try_stitch_once(imgA, imgB):
    gA = preprocess_gray(imgA)
    gB = preprocess_gray(imgB)
    maskA_feat = make_feature_mask(gA)
    maskB_feat = make_feature_mask(gB)
    out = detect_and_match(gA, gB, maskA_feat, maskB_feat)
    if out[0] is None:
        return None, "特征过少"
    ptsA, ptsB, matches = out
    # 仅平移估计
    M_tr, ninliers = estimate_translation_only(ptsA, ptsB)
    if M_tr is None or ninliers < 8:
        return None, "平移模型估计失败"
    # 计算画布并投影
    warpedA, warpedB, mA, mB = compute_canvas_and_warp(imgA, imgB, M_tr)
    # 回退融合（更强的对齐与明暗抑制）；detail 作为备选参考
    result = fallback_blend(warpedA, warpedB, mA, mB)
    if result is None:
        result = try_detail_pipeline(warpedA, warpedB, mA, mB)
    info = f"translation-only | inliers={ninliers} | matches={len(matches)}"
    return result, info

# ========= 双向尝试入口 =========
def stitch_two_images(path1='image1.jpg', path2='image2.jpg', out_path='stitched.jpg'):
    img1 = cv2.imread(path1, cv2.IMREAD_COLOR)
    img2 = cv2.imread(path2, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise FileNotFoundError("读取图片失败，请确认路径和文件名")
    res1, info1 = try_stitch_once(img1, img2)  # 2→1
    res2, info2 = try_stitch_once(img2, img1)  # 1→2
    print("顺序1: image2->image1", info1)
    print("顺序2: image1->image2", info2)
    pick = None
    if res1 is not None and res2 is not None:
        area1 = res1.shape[0] * res1.shape[1]
        area2 = res2.shape[0] * res2.shape[1]
        pick = res1 if area1 >= area2 else res2
    elif res1 is not None:
        pick = res1
    elif res2 is not None:
        pick = res2
    else:
        raise RuntimeError("拼接失败：请增大重叠比例或安装 opencv-contrib-python 以启用 detail 管线")
    if not cv2.imwrite(out_path, pick):
        raise IOError("写入输出文件失败")
    print("已保存:", out_path)

if __name__ == '__main__':
    stitch_two_images('image1.jpg', 'image2.jpg', 'panorama_result.jpg')

