import cv2
import numpy as np
import os
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ========= 配置 =========
MIN_OVERLAP_PIXELS = 800  # 重叠区最小像素数
ERODE_OVERLAP_KERNEL = 0  # 0=自适应；>0=固定像素
CROP_OUTPUT = False  # False: 不裁剪画布，避免左右被截

# 直线接缝（对等，不做融合）
SEAM_MARGIN_FRAC = 0.02  # 接缝在重叠框内的边距比例
SEAM_ORIENTATION = 'auto'  # 'auto'/'vertical'/'horizontal'
SEAM_TIE_TOL_FRAC = 0.05  # 代价相近(±5%)时优先选更靠近重叠中心的直线

# 多条带相位相关
N_STRIPS = 7
STRIP_W_FRAC = 0.28
STRIP_H_FRAC = 0.28
PHASE_RESP_MIN = 0.01

# 微角度校正（仅旋转B）
ALLOW_MICRO_ROTATION = True
MAX_ROT_DEG = 0.28  # 允许的最大微旋转角（度）
ROT_INTERP = cv2.INTER_NEAREST  # 旋转插值：INTER_NEAREST 尽量不改像素值


# ========= 基础工具 =========
def preprocess_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 增加直方图均衡化
    g_u8 = np.clip(g, 0, 255).astype(np.uint8)
    g_eq = cv2.equalizeHist(g_u8).astype(np.float32)

    blur = cv2.GaussianBlur(g_eq, (0, 0), 3.0)
    hp = g_eq - blur
    hp -= hp.mean()
    std = hp.std() + 1e-6
    hp /= std
    return hp


def float_to_u8(f):
    f = (f - f.min()) / (f.max() - f.min() + 1e-6)
    return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)


def make_feature_mask_u8(gray_u8):
    _, mask = cv2.threshold(gray_u8, 230, 255, cv2.THRESH_BINARY_INV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    return mask


def detect_and_match(img1_gray_u8, img2_gray_u8, mask1=None, mask2=None):
    good = []
    kp1 = kp2 = des1 = des2 = None
    try:
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1_gray_u8, mask1)
        kp2, des2 = sift.detectAndCompute(img2_gray_u8, mask2)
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
        orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8,
                             edgeThreshold=15, fastThreshold=10)
        kp1, des1 = orb.detectAndCompute(img1_gray_u8, mask1)
        kp2, des2 = orb.detectAndCompute(img2_gray_u8, mask2)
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

    # 增加基础矩阵验证
    if len(good) >= 8:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        # 使用基础矩阵进一步筛选匹配点
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
        if mask is not None:
            mask = mask.ravel().astype(bool)
            pts1 = pts1[mask]
            pts2 = pts2[mask]

            if len(pts1) >= 8:
                return pts1, pts2, [m for i, m in enumerate(good) if mask[i]]

    if len(good) < 8:
        return None, None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return pts1, pts2, good


def estimate_translation_from_matches(ptsA, ptsB):
    M_aff, inl = cv2.estimateAffinePartial2D(
        ptsB, ptsA, method=cv2.RANSAC,
        ransacReprojThreshold=2.5, maxIters=7000, confidence=0.999, refineIters=50
    )
    if M_aff is None:
        return None, 0
    mask = inl.ravel().astype(bool) if inl is not None else np.ones(len(ptsA), dtype=bool)
    if mask.sum() < 4:
        return None, int(mask.sum())
    diffs = ptsA[mask] - ptsB[mask]
    t = np.median(diffs, axis=0).astype(np.float32)
    M = np.array([[1.0, 0.0, t[0]],
                  [0.0, 1.0, t[1]]], dtype=np.float32)
    return M, int(mask.sum())


def estimate_homography_from_matches(ptsA, ptsB):
    H, mask = cv2.findHomography(
        ptsB, ptsA, method=cv2.RANSAC,
        ransacReprojThreshold=2.5, maxIters=7000, confidence=0.999
    )
    if H is None:
        return None, 0
    return H, int(mask.sum())


def phasecorr_full_gray(a_f32, b_f32):
    ha, wa = a_f32.shape
    hb, wb = b_f32.shape
    H, W = min(ha, hb), min(wa, wb)
    ya0, xa0 = (ha - H) // 2, (wa - W) // 2
    yb0, xb0 = (hb - H) // 2, (wb - W) // 2
    A = a_f32[ya0:ya0 + H, xa0:xa0 + W].copy()
    B = b_f32[yb0:yb0 + H, xb0:xb0 + W].copy()
    wy = np.hanning(H).astype(np.float32)
    wx = np.hanning(W).astype(np.float32)
    WN = np.outer(wy, wx)
    A *= WN;
    B *= WN
    try:
        (dx, dy), resp = cv2.phaseCorrelate(A, B)
        return float(dx), float(dy), float(resp)
    except cv2.error:
        return 0.0, 0.0, 0.0


def ecc_center_gray(a_u8, b_u8):
    ha, wa = a_u8.shape
    hb, wb = b_u8.shape
    H, W = min(ha, hb), min(wa, wb)
    ya0, xa0 = (ha - H) // 2, (wa - W) // 2
    yb0, xb0 = (hb - H) // 2, (wb - W) // 2
    A = a_u8[ya0:ya0 + H, xa0:xa0 + W].astype(np.float32) / 255.0
    B = b_u8[yb0:yb0 + H, xb0:xb0 + W].astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:
        _, warp = cv2.findTransformECC(A, B, warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
        return float(warp[0, 2]), float(warp[1, 2])
    except cv2.error:
        return 0.0, 0.0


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
    warpedB = cv2.warpAffine(imgB, M_shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warpedA = np.zeros((H, W, 3), dtype=np.uint8)
    warpedA[ty:ty + h1, tx:tx + w1] = imgA
    maskA = np.zeros((H, W), dtype=np.uint8);
    maskA[ty:ty + h1, tx:tx + w1] = 255
    maskB = cv2.warpAffine(np.full((h2, w2), 255, dtype=np.uint8), M_shift, (W, H),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warpedA, warpedB, maskA, maskB


def compute_canvas_and_warp_homography(imgA, imgB, H):
    h1, w1 = imgA.shape[:2]
    h2, w2 = imgB.shape[:2]
    corners_b = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    corners_bw = cv2.perspectiveTransform(corners_b, H).reshape(-1, 2)
    corners_a = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    all_pts = np.vstack([corners_bw, corners_a])
    xmin, ymin = np.floor(all_pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_pts.max(axis=0)).astype(int)
    tx, ty = -int(xmin), -int(ymin)
    W, H_canvas = int(xmax - xmin), int(ymax - ymin)

    # 调整单应性矩阵以包含平移
    M_shift = H.copy()
    M_shift[0, 2] += tx
    M_shift[1, 2] += ty

    warpedB = cv2.warpPerspective(imgB, M_shift, (W, H_canvas), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warpedA = np.zeros((H_canvas, W, 3), dtype=np.uint8)
    warpedA[ty:ty + h1, tx:tx + w1] = imgA

    maskA = np.zeros((H_canvas, W), dtype=np.uint8)
    maskA[ty:ty + h1, tx:tx + w1] = 255

    maskB = cv2.warpPerspective(np.full((h2, w2), 255, dtype=np.uint8), M_shift, (W, H_canvas),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    return warpedA, warpedB, maskA, maskB


def shift_image_and_mask(img, mask, dx, dy):
    H, W = img.shape[:2]
    M = np.array([[1.0, 0.0, float(dx)],
                  [0.0, 1.0, float(dy)]], dtype=np.float32)
    img2 = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    mask2 = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img2, mask2


def rotate_image_and_mask(img, mask, angle_deg, interp_img=ROT_INTERP):
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle_deg, 1.0)
    img2 = cv2.warpAffine(img, M, (W, H), flags=interp_img, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask2 = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img2, mask2


def _overlap_core(maskA_u8, maskB_u8, H, W):
    overlap = ((maskA_u8 > 0) & (maskB_u8 > 0)).astype(np.uint8) * 255
    if ERODE_OVERLAP_KERNEL and ERODE_OVERLAP_KERNEL > 0:
        ksz = int(ERODE_OVERLAP_KERNEL)
    else:
        ksz = max(3, int(min(H, W) * 0.005))
    if ksz % 2 == 0:
        ksz += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    core = cv2.erode(overlap, kernel, iterations=1)
    return overlap, core


# ========= 细化与多条带 =========
def refine_ecc_multiscale(wA_gray_u8, wB_gray_u8, overlap_core, levels=2):
    if np.count_nonzero(overlap_core) < MIN_OVERLAP_PIXELS:
        return 0.0, 0.0
    ys, xs = np.where(overlap_core > 0)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    A = wA_gray_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
    B = wB_gray_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
    As, Bs = [A], [B]
    for _ in range(levels):
        As.append(cv2.pyrDown(As[-1]))
        Bs.append(cv2.pyrDown(Bs[-1]))
    dx, dy = 0.0, 0.0
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    for lvl in range(len(As) - 1, -1, -1):
        scale = 1.0 / (2 ** lvl)
        warp = np.array([[1, 0, dx * scale],
                         [0, 1, dy * scale]], dtype=np.float32)
        try:
            _, warp = cv2.findTransformECC(As[lvl], Bs[lvl], warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
            dx = warp[0, 2] / scale
            dy = warp[1, 2] / scale
        except cv2.error:
            continue
    return float(dx), float(dy)


def _strip_phasecorr(A, B):
    try:
        (dx, dy), resp = cv2.phaseCorrelate(A, B)
        return float(dx), float(dy), float(resp)
    except cv2.error:
        return 0.0, 0.0, 0.0


def multi_strip_phasecorr_vertical(wA_gray_f32, wB_gray_f32, overlap_mask,
                                   n_strips=N_STRIPS, strip_width_frac=STRIP_W_FRAC, min_resp=PHASE_RESP_MIN):
    if wA_gray_f32.shape != wB_gray_f32.shape:
        return 0.0, [], [], []
    if np.count_nonzero(overlap_mask) < MIN_OVERLAP_PIXELS:
        return 0.0, [], [], []
    ys, xs = np.where(overlap_mask > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    Wov = x1 - x0
    if Wov < 10:
        return 0.0, [], [], []
    w = max(6, int(Wov * strip_width_frac))
    step = max(3, int((Wov - w) / max(1, n_strips - 1)))
    centers = [];
    dys = [];
    resps = []
    for i in range(n_strips):
        xL = x0 + i * step
        xR = xL + w
        if xR > x1:
            break
        A = wA_gray_f32[y0:y1, xL:xR].astype(np.float32)
        B = wB_gray_f32[y0:y1, xL:xR].astype(np.float32)
        H, W = A.shape
        wy = np.hanning(H).astype(np.float32)
        wx = np.hanning(W).astype(np.float32)
        win = np.outer(wy, wx)
        dx, dy, resp = _strip_phasecorr(A * win, B * win)
        if resp >= min_resp:
            centers.append((xL + xR) * 0.5)
            dys.append(dy)
            resps.append(resp)
    if len(dys) == 0:
        return 0.0, [], [], []
    idx = np.argsort(resps)[::-1]
    k = max(3, int(len(idx) * 0.6))
    sel = idx[:k]
    dy_med = float(np.median(np.array(dys)[sel]))
    xs_prof = [centers[j] for j in sel]
    dy_prof = [dys[j] for j in sel]
    rs_prof = [resps[j] for j in sel]
    return dy_med, dy_prof, xs_prof, rs_prof


def multi_strip_phasecorr_horizontal(wA_gray_f32, wB_gray_f32, overlap_mask,
                                     n_strips=N_STRIPS, strip_height_frac=STRIP_H_FRAC, min_resp=PHASE_RESP_MIN):
    if wA_gray_f32.shape != wB_gray_f32.shape:
        return 0.0, [], [], []
    if np.count_nonzero(overlap_mask) < MIN_OVERLAP_PIXELS:
        return 0.0, [], [], []
    ys, xs = np.where(overlap_mask > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    Hov = y1 - y0
    if Hov < 10:
        return 0.0, [], [], []
    h = max(6, int(Hov * strip_height_frac))
    step = max(3, int((Hov - h) / max(1, n_strips - 1)))
    centers = [];
    dxs = [];
    resps = []
    for i in range(n_strips):
        yT = y0 + i * step
        yB = yT + h
        if yB > y1:
            break
        A = wA_gray_f32[yT:yB, x0:x1].astype(np.float32)
        B = wB_gray_f32[yT:yB, x0:x1].astype(np.float32)
        H, W = A.shape
        wy = np.hanning(H).astype(np.float32)
        wx = np.hanning(W).astype(np.float32)
        win = np.outer(wy, wx)
        dx, dy, resp = _strip_phasecorr(A * win, B * win)
        if resp >= min_resp:
            centers.append((yT + yB) * 0.5)
            dxs.append(dx)
            resps.append(resp)
    if len(dxs) == 0:
        return 0.0, [], [], []
    idx = np.argsort(resps)[::-1]
    k = max(3, int(len(idx) * 0.6))
    sel = idx[:k]
    dx_med = float(np.median(np.array(dxs)[sel]))
    ys_prof = [centers[j] for j in sel]
    dx_prof = [dxs[j] for j in sel]
    rs_prof = [resps[j] for j in sel]
    return dx_med, dx_prof, ys_prof, rs_prof


# ========= 布局推断（对等） =========
def infer_layout_sides(maskA_u8, maskB_u8):
    ysA, xsA = np.where(maskA_u8 > 0);
    ysB, xsB = np.where(maskB_u8 > 0)
    xA0, xA1 = xsA.min(), xsA.max();
    yA0, yA1 = ysA.min(), ysA.max()
    xB0, xB1 = xsB.min(), xsB.max();
    yB0, yB1 = ysB.min(), ysB.max()
    w_overlap = max(0, min(xA1, xB1) - max(xA0, xB0))
    h_overlap = max(0, min(yA1, yB1) - max(yA0, yB0))
    orientation = 'vertical' if h_overlap >= w_overlap else 'horizontal'
    a_left = (0.5 * (xA0 + xA1)) <= (0.5 * (xB0 + xB1))
    a_top = (0.5 * (yA0 + yA1)) <= (0.5 * (yB0 + yB1))
    return orientation, a_left, a_top


# ========= 微角度估计（从竖向条带剖面） =========
def estimate_micro_rotation_deg_from_strips(gAw_f32, gBw_f32, overlap_core):
    dy_med, dy_prof, xs_prof, rs_prof = multi_strip_phasecorr_vertical(
        gAw_f32, gBw_f32, overlap_core, n_strips=N_STRIPS, strip_width_frac=STRIP_W_FRAC, min_resp=PHASE_RESP_MIN
    )

    if len(dy_prof) < 5:  # 增加最小样本要求
        return 0.0

    # 使用加权最小二乘法拟合，权重为响应值
    xs_arr = np.array(xs_prof, dtype=np.float32)
    dys_arr = np.array(dy_prof, dtype=np.float32)
    weights = np.array(rs_prof, dtype=np.float32)

    # 归一化权重
    weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-6)

    # 加权线性拟合
    A = np.vstack([xs_arr, np.ones(len(xs_arr))]).T
    p, res, _, _ = np.linalg.lstsq(A * weights[:, np.newaxis], dys_arr * weights, rcond=None)

    slope = float(p[0])
    angle_deg = float(np.degrees(np.arctan(slope)))

    # 检查拟合质量
    if res and res[0] > 10.0:  # 残差过大，拒绝拟合
        return 0.0

    return angle_deg


# ========= 直线接缝（对等、无融合） =========
def straight_seam_compose_symmetric(wA, wB, mA, mB, orientation, a_left, a_top,
                                    margin_frac=SEAM_MARGIN_FRAC, tie_tol_frac=SEAM_TIE_TOL_FRAC):
    H, W = wA.shape[:2]
    overlap = ((mA > 0) & (mB > 0))
    onlyA = ((mA > 0) & (mB == 0))
    onlyB = ((mB > 0) & (mA == 0))
    res = np.zeros_like(wA)
    res[onlyA] = wA[onlyA]
    res[onlyB] = wB[onlyB]
    if np.count_nonzero(overlap) < MIN_OVERLAP_PIXELS:
        ys, xs = np.where(overlap)
        if len(xs) == 0:
            return res
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        if orientation == 'vertical':
            c = int(0.5 * (x0 + x1))
            left_mask = (np.arange(W) < c).reshape(1, -1)
            if a_left:
                res[overlap & left_mask] = wA[overlap & left_mask]
                res[overlap & (~left_mask)] = wB[overlap & (~left_mask)]
            else:
                res[overlap & left_mask] = wB[overlap & left_mask]
                res[overlap & (~left_mask)] = wA[overlap & (~left_mask)]
        else:
            r = int(0.5 * (y0 + y1))
            top_mask = (np.arange(H) < r).reshape(-1, 1)
            if a_top:
                res[overlap & top_mask] = wA[overlap & top_mask]
                res[overlap & (~top_mask)] = wB[overlap & (~top_mask)]
            else:
                res[overlap & top_mask] = wB[overlap & top_mask]
                res[overlap & (~top_mask)] = wA[overlap & (~top_mask)]
        return res

    ys, xs = np.where(overlap)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    mx = max(1, int((x1 - x0) * margin_frac))
    my = max(1, int((y1 - y0) * margin_frac))
    xv0, xv1 = x0 + mx, x1 - mx
    yv0, yv1 = y0 + my, y1 - my

    diff = cv2.cvtColor(cv2.absdiff(wA, wB), cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = cv2.GaussianBlur(diff, (0, 0), 1.0)

    if orientation == 'vertical':
        col_cost = np.full(W, np.inf, dtype=np.float64)
        if xv0 < xv1:
            for x in range(xv0, xv1):
                col_cost[x] = float(np.sum(diff[y0:y1, x]))
            idx_min = int(np.argmin(col_cost))
            min_cost = col_cost[idx_min]
            center = 0.5 * (x0 + x1)
            close = np.where(col_cost <= min_cost * (1.0 + tie_tol_frac))[0]
            if close.size > 0:
                idx = int(close[np.argmin(np.abs(close - center))])
            else:
                idx = idx_min
        else:
            idx = int(0.5 * (x0 + x1))
        left_mask = (np.arange(W) < idx).reshape(1, -1)
        if a_left:
            res[overlap & left_mask] = wA[overlap & left_mask]
            res[overlap & (~left_mask)] = wB[overlap & (~left_mask)]
        else:
            res[overlap & left_mask] = wB[overlap & left_mask]
            res[overlap & (~left_mask)] = wA[overlap & (~left_mask)]
    else:
        row_cost = np.full(H, np.inf, dtype=np.float64)
        if yv0 < yv1:
            for y in range(yv0, yv1):
                row_cost[y] = float(np.sum(diff[y, x0:x1]))
            idx_min = int(np.argmin(row_cost))
            min_cost = row_cost[idx_min]
            center = 0.5 * (y0 + y1)
            close = np.where(row_cost <= min_cost * (1.0 + tie_tol_frac))[0]
            if close.size > 0:
                idx = int(close[np.argmin(np.abs(close - center))])
            else:
                idx = idx_min
        else:
            idx = int(0.5 * (y0 + y1))
        top_mask = (np.arange(H) < idx).reshape(-1, 1)
        if a_top:
            res[overlap & top_mask] = wA[overlap & top_mask]
            res[overlap & (~top_mask)] = wB[overlap & (~top_mask)]
        else:
            res[overlap & top_mask] = wB[overlap & top_mask]
            res[overlap & (~top_mask)] = wA[overlap & (~top_mask)]
    return res


# ========= 主流程 =========
def try_stitch_once(imgA, imgB):
    # 预处理
    gA_f = preprocess_gray(imgA)
    gB_f = preprocess_gray(imgB)
    gA_u8 = float_to_u8(gA_f)
    gB_u8 = float_to_u8(gB_f)
    maskA_feat = make_feature_mask_u8(gA_u8)
    maskB_feat = make_feature_mask_u8(gB_u8)

    # 三路候选初始化
    M1 = None;
    inliers1 = 0
    H1 = None;
    inliersH = 0
    out = detect_and_match(gA_u8, gB_u8, maskA_feat, maskB_feat)
    if out[0] is not None:
        ptsA, ptsB, _ = out
        M1, inliers1 = estimate_translation_from_matches(ptsA, ptsB)
        H1, inliersH = estimate_homography_from_matches(ptsA, ptsB)

    dx2, dy2, resp2 = phasecorr_full_gray(gA_f, gB_f)
    M2 = np.array([[1, 0, dx2], [0, 1, dy2]], dtype=np.float32) if resp2 > 0 else None

    dx3, dy3 = ecc_center_gray(gA_u8, gB_u8)
    M3 = np.array([[1, 0, dx3], [0, 1, dy3]], dtype=np.float32)

    # 选择最佳初始变换
    candidates = []
    for tag, M, use_homography in [('kpt', H1, True), ('pc', M2, False), ('ecc', M3, False)]:
        if M is None:
            continue

        if use_homography:  # 单应性矩阵
            wA, wB, mA, mB = compute_canvas_and_warp_homography(imgA, imgB, M)
        else:  # 仿射变换
            wA, wB, mA, mB = compute_canvas_and_warp(imgA, imgB, M)

        overlap = ((mA > 0) & (mB > 0))
        ov_count = int(np.count_nonzero(overlap))
        score = -1e9
        if ov_count > 0:
            gAw = cv2.cvtColor(wA, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gBw = cv2.cvtColor(wB, cv2.COLOR_BGR2GRAY).astype(np.float32)
            A = gAw[overlap];
            B = gBw[overlap]
            A = (A - A.mean()) / (A.std() + 1e-6)
            B = (B - B.mean()) / (B.std() + 1e-6)
            corr = float(np.mean(A * B))
            score = corr + 1e-6 * np.log(ov_count + 1)
        candidates.append((score, tag, M, use_homography))

    if not candidates:
        return None, "无可用初始平移"
    candidates.sort(reverse=True)
    M_init = candidates[0][2]
    init_tag = candidates[0][1]
    use_homography = candidates[0][3]

    # 画布与掩码
    if use_homography:
        wA, wB, mA, mB = compute_canvas_and_warp_homography(imgA, imgB, M_init)
    else:
        wA, wB, mA, mB = compute_canvas_and_warp(imgA, imgB, M_init)

    H, W = wA.shape[:2]
    mA_u8 = (mA > 0).astype(np.uint8) * 255
    mB_u8 = (mB > 0).astype(np.uint8) * 255
    overlap, core = _overlap_core(mA_u8, mB_u8, H, W)

    # ECC 平移细化
    gAw_u8 = cv2.cvtColor(wA, cv2.COLOR_BGR2GRAY)
    gBw_u8 = cv2.cvtColor(wB, cv2.COLOR_BGR2GRAY)
    dx_ecc, dy_ecc = refine_ecc_multiscale(gAw_u8, gBw_u8, core, levels=2)
    if abs(dx_ecc) > 0.01 or abs(dy_ecc) > 0.01:
        wB, mB_u8 = shift_image_and_mask(wB, mB_u8, dx_ecc, dy_ecc)
        gBw_u8, _ = shift_image_and_mask(gBw_u8, mB_u8, dx_ecc, dy_ecc)
        overlap, core = _overlap_core(mA_u8, mB_u8, H, W)

    # 微角度校正（可选）
    if ALLOW_MICRO_ROTATION and np.count_nonzero(core) >= 2 * MIN_OVERLAP_PIXELS:  # 提高阈值
        gAw_f = gAw_u8.astype(np.float32)
        gBw_f = gBw_u8.astype(np.float32)
        ang = estimate_micro_rotation_deg_from_strips(gAw_f, gBw_f, core)
        ang_clamped = float(np.clip(ang, -MAX_ROT_DEG, MAX_ROT_DEG))
        if abs(ang_clamped) > 0.01:
            wB, mB_u8 = rotate_image_and_mask(wB, mB_u8, ang_clamped, interp_img=ROT_INTERP)
            gBw_u8, _ = rotate_image_and_mask(gBw_u8, mB_u8, ang_clamped, interp_img=cv2.INTER_NEAREST)
            # 旋转后再一次 ECC 平移细化
            overlap, core = _overlap_core(mA_u8, mB_u8, H, W)
            dx_e2, dy_e2 = refine_ecc_multiscale(gAw_u8, gBw_u8, core, levels=2)
            if abs(dx_e2) > 0.01 or abs(dy_e2) > 0.01:
                wB, mB_u8 = shift_image_and_mask(wB, mB_u8, dx_e2, dy_e2)
                gBw_u8, _ = shift_image_and_mask(gBw_u8, mB_u8, dx_e2, dy_e2)
                overlap, core = _overlap_core(mA_u8, mB_u8, H, W)

    # 只进行一次纵向调整
    gAw_f = gAw_u8.astype(np.float32)
    gBw_f = gBw_u8.astype(np.float32)
    dy_med, _, _, _ = multi_strip_phasecorr_vertical(gAw_f, gBw_f, core, strip_width_frac=0.24)
    if abs(dy_med) > 0.01:
        wB, mB_u8 = shift_image_and_mask(wB, mB_u8, 0.0, dy_med)
        gBw_u8, _ = shift_image_and_mask(gBw_u8, mB_u8, 0.0, dy_med)
        overlap, core = _overlap_core(mA_u8, mB_u8, H, W)

    # 自动推断布局与侧向
    orientation_auto, a_left, a_top = infer_layout_sides(mA_u8, mB_u8)
    orientation = SEAM_ORIENTATION if SEAM_ORIENTATION != 'auto' else orientation_auto

    # 直线接缝（对等）
    result = straight_seam_compose_symmetric(
        wA, wB, mA_u8, mB_u8,
        orientation=orientation, a_left=a_left, a_top=a_top,
        margin_frac=SEAM_MARGIN_FRAC, tie_tol_frac=SEAM_TIE_TOL_FRAC
    )

    info = f"init={init_tag} | ori={orientation} | A_left={a_left}, A_top={a_top}"
    if CROP_OUTPUT:
        combined = ((mA_u8 > 0) | (mB_u8 > 0)).astype(np.uint8)
        ys = np.any(combined > 0, axis=1)
        xs = np.any(combined > 0, axis=0)
        if ys.any() and xs.any():
            y_min, y_max = np.where(ys)[0][0], np.where(ys)[0][-1]
            x_min, x_max = np.where(xs)[0][0], np.where(xs)[0][-1]
            result = result[y_min:y_max + 1, x_min:x_max + 1]

    return result, info


def stitch_two_images(path1='image1.jpg', path2='image2.jpg', out_path='stitched.jpg'):
    img1 = cv2.imread(path1, cv2.IMREAD_COLOR)
    img2 = cv2.imread(path2, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise FileNotFoundError("读取图片失败")
    res1, info1 = try_stitch_once(img1, img2)
    res2, info2 = try_stitch_once(img2, img1)
    logger.info("顺序1 (image2->image1): " + info1)
    logger.info("顺序2 (image1->image2): " + info2)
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
        raise RuntimeError("拼接失败：重叠过小或素材不满足仅平移假设")
    if not cv2.imwrite(out_path, pick):
        raise IOError("写入输出文件失败")
    logger.info("已保存: " + out_path)
    return True


# ========= 添加遍历文件夹的代码 =========
def batch_process_folders(root_folder):
    if not os.path.exists(root_folder):
        raise FileNotFoundError(f"{root_folder} 不存在")

    subfolders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f))]
    valid_folders = sorted(subfolders)  # 按名称排序所有文件夹

    for folder in valid_folders:
        folder_path = os.path.join(root_folder, folder)
        logger.info(f"处理文件夹: {folder_path}")

        img1_path = os.path.join(folder_path, "image1.jpg")
        img2_path = os.path.join(folder_path, "image2.jpg")
        output_path = os.path.join(folder_path, "merged_result.jpg")

        # 检查文件是否存在
        for p in [img1_path, img2_path]:
            if not os.path.exists(p):
                logger.warning(f" {p} 不存在")
                continue

        try:
            success = stitch_two_images(img1_path, img2_path, output_path)
            if success:
                logger.info(f"文件夹 {folder} 处理成功")
            else:
                logger.error(f"文件夹 {folder} 处理失败")
        except Exception as e:
            logger.error(f"处理文件夹 {folder} 时出错: {e}")


if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    zu_folder = os.path.join(current_dir, "zu")

    try:
        logger.info("开始处理...")
        batch_process_folders(zu_folder)
        logger.info("完成！")
    except Exception as e:
        logger.exception("处理失败")