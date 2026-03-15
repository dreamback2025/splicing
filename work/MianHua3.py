import os
from pathlib import Path
import numpy as np
import cv2

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    path = str(path)
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, flags)
    except Exception:
        img = None
    if img is None:
        img = cv2.imread(path, flags)
    return img

def to_gray_float(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32) / 255.0

def gradient_img(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    m, s = float(mag.mean()), float(mag.std() + 1e-6)
    return (mag - m) / s

def resize_to_same_height(imgL, imgR, target_h=None):
    if target_h is None:
        target_h = min(imgL.shape[0], imgR.shape[0])
    def resize_h(im, H):
        h, w = im.shape[:2]
        new_w = max(1, int(round(w * H / h)))
        return cv2.resize(im, (new_w, H), interpolation=cv2.INTER_AREA)
    return resize_h(imgL, target_h), resize_h(imgR, target_h)

def build_pyr(img, levels=3):
    pyr = [img]
    for _ in range(1, levels):
        img = cv2.pyrDown(img)
        pyr.append(img)
    return pyr[::-1]

def zncc(a, b, eps=1e-8):
    am = a - a.mean()
    bm = b - b.mean()
    denom = np.linalg.norm(am) * np.linalg.norm(bm) + eps
    if denom <= eps:
        return -1.0
    return float((am * bm).sum() / denom)

def search_overlap_multiscale(gL, gR,
                              min_overlap_px=None, max_overlap_px=None,
                              v_search_px=12, levels=3):
    H, wL = gL.shape
    _, wR = gR.shape

    if min_overlap_px is None or max_overlap_px is None:
        wmin = min(wL, wR)
        if min_overlap_px is None:
            min_overlap_px = int(round(wmin * 0.12))
        if max_overlap_px is None:
            max_overlap_px = int(round(wmin * 0.35))
    min_overlap_px = max(5, min_overlap_px)
    max_overlap_px = min(max_overlap_px, min(wL, wR) - 1)

    Lp = build_pyr(gradient_img(gL), levels=levels)
    Rp = build_pyr(gradient_img(gR), levels=levels)

    best = {'s': max(min_overlap_px, 8), 'v': 0, 'score': -np.inf}
    for lvl in range(levels):
        Ls = Lp[lvl]; Rs = Rp[lvl]
        Hs, wLs = Ls.shape; _, wRs = Rs.shape

        scale = Ls.shape[0] / H
        min_s = max(5, int(round(min_overlap_px * scale)))
        max_s = min(int(round(max_overlap_px * scale)), min(wLs, wRs) - 1)
        if min_s > max_s:
            continue

        if lvl == 0:
            step_s = max(2, (max_s - min_s) // 40)
            v_rad = max(0, int(round(v_search_px * scale)))
            s_candidates = list(range(min_s, max_s + 1, step_s))
            v_candidates = list(range(-v_rad, v_rad + 1))
        else:
            s_prev = int(round(best['s'] * (Ls.shape[0] / Lp[lvl-1].shape[0])))
            v_prev = int(round(best['v'] * (Ls.shape[0] / Lp[lvl-1].shape[0])))
            rad_s = max(6, (max_s - min_s) // 30)
            rad_v = max(2, int(round(2 * scale)))
            s_candidates = list(range(max(min_s, s_prev - rad_s), min(max_s, s_prev + rad_s) + 1))
            v_candidates = list(range(v_prev - rad_v, v_prev + rad_v + 1))

        for s in s_candidates:
            for v in v_candidates:
                if abs(v) >= Hs:
                    continue
                if v >= 0:
                    yL0, yR0, Hov = 0, v, Hs - v
                else:
                    yL0, yR0, Hov = -v, 0, Hs + v
                if Hov <= 4:
                    continue
                a = Ls[yL0:yL0 + Hov, wLs - s:wLs]
                b = Rs[yR0:yR0 + Hov, 0:s]
                score = zncc(a, b)
                if score > best['score']:
                    best.update(s=s, v=v, score=score)

    s0 = int(round(best['s'] * (H / Lp[-1].shape[0])))
    v0 = int(round(best['v'] * (H / Lp[-1].shape[0])))

    s_min = max(min_overlap_px, s0 - 8)
    s_max = min(max_overlap_px, s0 + 8)
    v_min = v0 - 3
    v_max = v0 + 3
    best_full = {'s': s0, 'v': v0, 'score': -np.inf}
    for s in range(s_min, s_max + 1):
        for v in range(v_min, v_max + 1):
            if abs(v) >= H:
                continue
            if v >= 0:
                yL0, yR0, Hov = 0, v, H - v
            else:
                yL0, yR0, Hov = -v, 0, H + v
            if Hov <= 4:
                continue
            a = gL[yL0:yL0 + Hov, gL.shape[1] - s:gL.shape[1]]
            b = gR[yR0:yR0 + Hov, 0:s]
            score = zncc(a, b)
            if score > best_full['score']:
                best_full.update(s=s, v=v, score=score)

    return best_full['s'], best_full['v'], best_full['score'], (min_overlap_px, max_overlap_px)

def stitch_left_right(imgL_bgr, imgR_bgr,
                      overlap_ratio_range=(0.12, 0.35),
                      v_search_px=12, levels=3, blend=True, target_h=None):
    if imgL_bgr is None or imgR_bgr is None:
        raise ValueError('输入图像为空')
    L, R = resize_to_same_height(imgL_bgr, imgR_bgr, target_h=target_h)
    gL = to_gray_float(L)
    gR = to_gray_float(R)

    wmin = min(L.shape[1], R.shape[1])
    min_ov = int(round(wmin * overlap_ratio_range[0]))
    max_ov = int(round(wmin * overlap_ratio_range[1]))

    s, v, score, (min_ov_px, max_ov_px) = search_overlap_multiscale(
        gL, gR,
        min_overlap_px=min_ov,
        max_overlap_px=max_ov,
        v_search_px=v_search_px,
        levels=levels
    )

    h, wL = L.shape[:2]
    _, wR = R.shape[:2]
    Hc = h + abs(v)
    Wc = wL + wR - s

    canvas = np.zeros((Hc, Wc, 3), dtype=np.float32)
    weight = np.zeros((Hc, Wc, 1), dtype=np.float32)

    Lf = L.astype(np.float32) / 255.0
    Rf = R.astype(np.float32) / 255.0

    yL = max(0, -v)
    yR = max(0, v)
    xL = 0
    xR = wL - s

    canvas[yL:yL + h, xL:xL + wL] += Lf
    weight[yL:yL + h, xL:xL + wL] += 1.0

    canvas[yR:yR + h, xR:xR + wR] += Rf
    weight[yR:yR + h, xR:xR + wR] += 1.0

    if blend:
        y0 = max(yL, yR)
        Hov = h - abs(v)
        x0 = xR
        wov = s
        if Hov > 0 and wov > 0:
            alpha = np.linspace(1.0, 0.0, wov, dtype=np.float32)[np.newaxis, :, np.newaxis]
            lp = Lf[(y0 - yL):(y0 - yL) + Hov, wL - wov:wL]
            rp = Rf[(y0 - yR):(y0 - yR) + Hov, 0:wov]
            blended = lp * alpha + rp * (1.0 - alpha)
            canvas[y0:y0 + Hov, x0:x0 + wov] = blended
            weight[y0:y0 + Hov, x0:x0 + wov] = 1.0

    weight[weight == 0] = 1.0
    out = (canvas / weight).clip(0, 1)
    out_bgr = (out * 255.0 + 0.5).astype(np.uint8)

    info = {
        'overlap_px': s,
        'vertical_offset_px': v,
        'zncc': score,
        'search_overlap_range_px': (min_ov_px, max_ov_px)
    }
    return out_bgr, info

def auto_stitch_two_images(imgA, imgB,
                           overlap_ratio_range=(0.12, 0.35),
                           v_search_px=16, levels=3, blend=True, target_h=None):
    # 尝试 A-左/B-右
    out1, info1 = stitch_left_right(
        imgA, imgB,
        overlap_ratio_range=overlap_ratio_range,
        v_search_px=v_search_px,
        levels=levels,
        blend=blend,
        target_h=target_h
    )
    # 尝试 B-左/A-右
    out2, info2 = stitch_left_right(
        imgB, imgA,
        overlap_ratio_range=overlap_ratio_range,
        v_search_px=v_search_px,
        levels=levels,
        blend=blend,
        target_h=target_h
    )
    # 选择 zncc 得分更高的方案
    if info1['zncc'] >= info2['zncc']:
        orientation = 'image1-left, image2-right'
        return out1, info1, orientation
    else:
        orientation = 'image2-left, image1-right'
        return out2, info2, orientation

if __name__ == '__main__':
    base = Path(__file__).parent  # 确保图片与脚本同目录
    img1_path = base / 'image1.jpg'
    img2_path = base / 'image2.jpg'

    if not img1_path.exists() or not img2_path.exists():
        # 也可改成绝对路径
        raise FileNotFoundError(f'找不到图片：\n{img1_path}\n{img2_path}')

    img1 = imread_unicode(img1_path)
    img2 = imread_unicode(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError('读图失败，请检查路径/权限/文件完整性')

    # 自动判定左右并拼接
    merged, info, orientation = auto_stitch_two_images(
        img1, img2,
        overlap_ratio_range=(0.12, 0.35),
        v_search_px=16,
        levels=3,
        blend=True,
        target_h=None  # 可设为固定高度如 1000，加速并统一输出尺度
    )
    print('orientation:', orientation)
    print('info:', info)

    out_path = base / 'merged_result.jpg'  # 输出名：merged_result
    cv2.imwrite(str(out_path), merged)
    print('保存到：', out_path)