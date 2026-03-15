import os
import cv2
import numpy as np
import logging
from typing import Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import feature
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EnhancedImageStitcher:
    def __init__(self):
        self.debug_info = {}

    def normalized_cross_correlation(self, col1: np.ndarray, col2: np.ndarray) -> float:
        """计算两个列向量的归一化互相关 (NCC)"""
        if col1.shape != col2.shape:
            min_height = min(col1.shape[0], col2.shape[0])
            col1 = col1[:min_height]
            col2 = col2[:min_height]

        # 添加小常数避免除零
        col1_norm = (col1 - np.mean(col1)) / (np.std(col1) + 1e-8)
        col2_norm = (col2 - np.mean(col2)) / (np.std(col2) + 1e-8)
        return float(np.sum(col1_norm * col2_norm) / len(col1_norm))

    def enhanced_ncc_with_gradient(self, patch1: np.ndarray, patch2: np.ndarray) -> float:
        """增强NCC，结合梯度信息"""
        if len(patch1.shape) == 3:
            patch1_gray = cv2.cvtColor(patch1, cv2.COLOR_BGR2GRAY)
            patch2_gray = cv2.cvtColor(patch2, cv2.COLOR_BGR2GRAY)
        else:
            patch1_gray = patch1
            patch2_gray = patch2

        # 计算传统NCC
        ncc_score = self.normalized_cross_correlation(patch1_gray.flatten(), patch2_gray.flatten())

        # 计算梯度信息
        grad1_x = cv2.Sobel(patch1_gray, cv2.CV_64F, 1, 0, ksize=3)
        grad1_y = cv2.Sobel(patch1_gray, cv2.CV_64F, 0, 1, ksize=3)
        grad2_x = cv2.Sobel(patch2_gray, cv2.CV_64F, 1, 0, ksize=3)
        grad2_y = cv2.Sobel(patch2_gray, cv2.CV_64F, 0, 1, ksize=3)

        # 计算梯度方向的相似性
        grad1_mag = np.sqrt(grad1_x ** 2 + grad1_y ** 2)
        grad2_mag = np.sqrt(grad2_x ** 2 + grad2_y ** 2)

        grad_ncc = self.normalized_cross_correlation(grad1_mag.flatten(), grad2_mag.flatten())

        # 结合传统NCC和梯度NCC
        return 0.7 * ncc_score + 0.3 * grad_ncc

    def validate_match_region(self, left_img: np.ndarray, right_img: np.ndarray,
                              left_col: int, right_col: int, mode: str = "scans") -> bool:
        """验证匹配区域是否合理"""
        h, w_left = left_img.shape[:2]
        _, w_right = right_img.shape[:2]

        if mode == "scans":
            # 扫描图像的几何约束
            left_ratio = left_col / w_left
            right_ratio = right_col / w_right

            # 左图匹配点应该在右侧，右图匹配点应该在左侧
            if left_ratio < 0.4 or right_ratio > 0.6:
                logger.warning(f"匹配点位置异常: 左图{left_ratio:.2f}, 右图{right_ratio:.2f}")
                return False

        return True

    def adaptive_column_block_match(self, left_img: np.ndarray, right_img: np.ndarray,
                                    block_size: int = 15, search_range: Optional[int] = None,
                                    min_similarity: float = 0.5, mode: str = "scans") -> Tuple[int, int, float, Dict]:
        """自适应列块匹配，返回最佳匹配位置和调试信息"""
        debug_data = {
            'block_sizes_tested': [],
            'similarity_scores': [],
            'search_ranges': [],
            'best_matches_per_block': [],
            'failure_reasons': [],
            'mode': mode
        }

        min_height = min(left_img.shape[0], right_img.shape[0])
        left_img = left_img[:min_height, :]
        right_img = right_img[:min_height, :]

        if len(left_img.shape) == 3:
            left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_img
            right_gray = right_img

        w_left = left_gray.shape[1]
        w_right = right_gray.shape[1]

        # 根据模式设置搜索区域约束
        if mode == "scans":
            # 扫描图像：左图从中间区域取块，右图从左侧区域搜索
            left_min_col = w_left * 3 // 5  # 左图从3/5宽度开始
            left_max_col = w_left - 100  # 左图到边缘结束
            right_min_col = 0  # 右图从0开始
            right_max_col = w_right // 2  # 右图到1/2宽度结束

            # 在左图约束区域内选取多个起始点
            left_block_starts = [
                left_min_col,
                (left_min_col + left_max_col) // 2,
                left_max_col - 50
            ]
        else:
            # 其他模式使用原有策略
            left_min_col = 0
            left_max_col = w_left
            right_min_col = 0
            right_max_col = w_right
            left_block_starts = [max(0, (w_left - block_size) // 2)]

        # 动态调整块大小
        min_width = min(w_left, w_right)
        block_sizes_to_try = [
            max(15, min_width // 40),
            max(25, min_width // 30),
            max(35, min_width // 25),
            max(50, min_width // 20)
        ]
        block_sizes_to_try = [bs for bs in block_sizes_to_try if bs % 2 == 1]  # 确保奇数
        block_sizes_to_try = list(set(block_sizes_to_try))  # 去重

        best_overall_similarity = -1.0
        best_overall_match = (0, 0, 0)  # left_col, right_col, block_size

        for current_block_size in block_sizes_to_try:
            if current_block_size > min(w_left, w_right):
                continue

            debug_data['block_sizes_tested'].append(current_block_size)

            max_search = w_right - current_block_size + 1
            search_end = max_search if search_range is None else min(search_range, max_search)

            # 限制搜索范围
            search_start = right_min_col
            search_end = min(search_end, right_max_col)

            debug_data['search_ranges'].append(search_end)

            best_similarity_this_block = -1.0
            best_match_this_block = (left_block_starts[0], 0)

            similarity_distribution = []

            for left_block_start in left_block_starts:
                # 确保块在左图约束区域内
                if (left_block_start < left_min_col or
                        left_block_start + current_block_size > left_max_col):
                    continue

                left_block_cols = list(range(left_block_start, left_block_start + current_block_size))

                for candidate_pos in range(search_start, search_end):
                    total_similarity = 0.0
                    valid_pairs = 0

                    for i, left_col_idx in enumerate(left_block_cols):
                        right_col_idx = candidate_pos + i
                        if right_col_idx < w_right:
                            # 使用增强的NCC
                            similarity = self.enhanced_ncc_with_gradient(
                                left_gray[:, left_col_idx:left_col_idx + 1],
                                right_gray[:, right_col_idx:right_col_idx + 1]
                            )
                            total_similarity += similarity
                            valid_pairs += 1

                    if valid_pairs > 0:
                        avg_similarity = total_similarity / valid_pairs
                        similarity_distribution.append(avg_similarity)

                        if avg_similarity > best_similarity_this_block:
                            best_similarity_this_block = avg_similarity
                            best_match_this_block = (left_block_cols[0], candidate_pos)
                    else:
                        similarity_distribution.append(-1.0)

            debug_data['similarity_scores'].extend(similarity_distribution)
            debug_data['best_matches_per_block'].append({
                'block_size': current_block_size,
                'best_similarity': best_similarity_this_block,
                'best_match': best_match_this_block,
                'similarity_distribution': similarity_distribution
            })

            if best_similarity_this_block > best_overall_similarity:
                best_overall_similarity = best_similarity_this_block
                best_overall_match = (*best_match_this_block, current_block_size)

        # 验证匹配结果
        left_match_col, right_match_col, block_size = best_overall_match

        if not self.validate_match_region(left_img, right_img, left_match_col, right_match_col, mode):
            logger.warning("匹配点位置不合理，使用启发式位置")
            # 使用启发式位置
            if mode == "scans":
                left_match_col = w_left * 3 // 4
                right_match_col = w_right // 4
                best_overall_similarity = max(best_overall_similarity, 0.5)  # 不低于0.5

        if best_overall_similarity < min_similarity:
            debug_data['failure_reasons'].append(f"最高相似度 {best_overall_similarity:.4f} 低于阈值 {min_similarity}")

            # 尝试多尺度匹配
            logger.info("尝试多尺度匹配...")
            multi_scale_result = self.multi_scale_match(left_img, right_img, min_similarity, mode)
            if multi_scale_result:
                left_match_col, right_match_col, similarity = multi_scale_result
                # 验证多尺度匹配结果
                if not self.validate_match_region(left_img, right_img, left_match_col, right_match_col, mode):
                    logger.warning("多尺度匹配结果位置不合理，使用启发式位置")
                    if mode == "scans":
                        left_match_col = w_left * 3 // 4
                        right_match_col = w_right // 4
                        similarity = 0.5
                return left_match_col, right_match_col, similarity, debug_data

        return left_match_col, right_match_col, best_overall_similarity, debug_data

    def multi_scale_match(self, left_img: np.ndarray, right_img: np.ndarray,
                          min_similarity: float, mode: str) -> Optional[Tuple[int, int, float]]:
        """多尺度匹配策略"""
        scales = [0.5, 0.75, 1.0]

        for scale in scales:
            if scale != 1.0:
                left_scaled = cv2.resize(left_img, (0, 0), fx=scale, fy=scale)
                right_scaled = cv2.resize(right_img, (0, 0), fx=scale, fy=scale)
            else:
                left_scaled = left_img
                right_scaled = right_img

            try:
                left_match, right_match, similarity, _ = self.adaptive_column_block_match(
                    left_scaled, right_scaled, min_similarity=0.4, mode=mode
                )

                if similarity >= min_similarity:
                    # 将结果映射回原始尺度
                    if scale != 1.0:
                        left_match = int(left_match / scale)
                        right_match = int(right_match / scale)

                    return left_match, right_match, similarity

            except Exception as e:
                logger.warning(f"尺度 {scale} 匹配失败: {e}")
                continue

        return None

    def create_comprehensive_debug_images(self, left_img: np.ndarray, right_img: np.ndarray,
                                          left_match_col: int, right_match_col: int,
                                          block_size: int, debug_data: Dict, output_dir: str, folder_name: str):
        """创建全面的调试图像"""
        debug_dir = os.path.join(output_dir, folder_name)
        os.makedirs(debug_dir, exist_ok=True)

        # 创建基础调试图像
        if len(left_img.shape) == 2:
            left_debug = cv2.cvtColor(left_img, cv2.COLOR_GRAY2BGR)
        else:
            left_debug = left_img.copy()
        if len(right_img.shape) == 2:
            right_debug = cv2.cvtColor(right_img, cv2.COLOR_GRAY2BGR)
        else:
            right_debug = right_img.copy()

        h, w = left_debug.shape[:2]

        # 标记匹配区域
        for i in range(block_size):
            col_pos = left_match_col + i
            if col_pos < w:
                color = (0, 100 + 50 * i, 255 - 50 * i)
                cv2.line(left_debug, (col_pos, 0), (col_pos, h - 1), color, 2)
        cv2.line(left_debug, (left_match_col, 0), (left_match_col, h - 1), (0, 0, 255), 3)

        h, w = right_debug.shape[:2]
        for i in range(block_size):
            col_pos = right_match_col + i
            if col_pos < w:
                color = (0, 100 + 50 * i, 255 - 50 * i)
                cv2.line(right_debug, (col_pos, 0), (col_pos, h - 1), color, 2)
        cv2.line(right_debug, (right_match_col, 0), (right_match_col, h - 1), (0, 0, 255), 3)

        # 添加信息文本
        cv2.putText(left_debug, f"Block Size: {block_size}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(left_debug, f"Start Col: {left_match_col}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(right_debug, f"Match Start: {right_match_col}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 保存基础调试图像
        debug_img1_path = os.path.join(debug_dir, "debug_img1.jpg")
        debug_img2_path = os.path.join(debug_dir, "debug_img2.jpg")
        cv2.imwrite(debug_img1_path, left_debug)
        cv2.imwrite(debug_img2_path, right_debug)

        # 创建相似度分布图
        self.create_similarity_visualization(debug_data, debug_dir)

        # 保存调试数据
        debug_info_path = os.path.join(debug_dir, "debug_info.json")
        with open(debug_info_path, 'w', encoding='utf-8') as f:
            json.dump(debug_data, f, ensure_ascii=False, indent=2)

        logger.info("调试图像已保存: %s, %s", debug_img1_path, debug_img2_path)

    def create_similarity_visualization(self, debug_data: Dict, debug_dir: str):
        """创建相似度分布可视化"""
        if not debug_data.get('best_matches_per_block'):
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Image Stitching Analysis', fontsize=16)

        # 1. 不同块大小的最佳相似度
        block_sizes = [match['block_size'] for match in debug_data['best_matches_per_block']]
        similarities = [match['best_similarity'] for match in debug_data['best_matches_per_block']]

        axes[0, 0].bar(block_sizes, similarities, color='skyblue', alpha=0.7)
        axes[0, 0].set_xlabel('Block Size')
        axes[0, 0].set_ylabel('Best Similarity Score')
        axes[0, 0].set_title('Similarity vs Block Size')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 相似度分布直方图
        all_similarities = debug_data.get('similarity_scores', [])
        if all_similarities:
            axes[0, 1].hist(all_similarities, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
            axes[0, 1].set_xlabel('Similarity Score')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('Similarity Score Distribution')
            axes[0, 1].grid(True, alpha=0.3)

        # 3. 最佳匹配的相似度分布
        if len(debug_data['best_matches_per_block']) > 0:
            match_data = debug_data['best_matches_per_block'][0]
            if 'similarity_distribution' in match_data:
                similarity_dist = match_data['similarity_distribution']
                axes[1, 0].plot(similarity_dist, color='green', alpha=0.7)
                axes[1, 0].set_xlabel('Search Position')
                axes[1, 0].set_ylabel('Similarity Score')
                axes[1, 0].set_title('Similarity Distribution Across Search Range')
                axes[1, 0].grid(True, alpha=0.3)

        # 4. 块大小与搜索范围的关系
        if debug_data.get('search_ranges'):
            axes[1, 1].scatter(block_sizes[:len(debug_data['search_ranges'])],
                               debug_data['search_ranges'],
                               color='purple', alpha=0.7, s=100)
            axes[1, 1].set_xlabel('Block Size')
            axes[1, 1].set_ylabel('Search Range')
            axes[1, 1].set_title('Block Size vs Search Range')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        analysis_path = os.path.join(debug_dir, "similarity_analysis.png")
        plt.savefig(analysis_path, dpi=300, bbox_inches="tight")
        plt.close()

    def enhanced_stitch_images(self, left_img: np.ndarray, right_img: np.ndarray,
                               left_match_col: int, right_match_col: int) -> np.ndarray:
        """增强的图像拼接，包含混合处理"""
        h = min(left_img.shape[0], right_img.shape[0])
        left_img = left_img[:h]
        right_img = right_img[:h]

        offset = left_match_col - right_match_col
        left_x0 = max(0, -offset)
        right_x0 = max(0, offset)
        total_width = max(left_x0 + left_img.shape[1], right_x0 + right_img.shape[1])

        if left_img.ndim == 3:
            canvas = np.zeros((h, total_width, 3), dtype=np.uint8)
        else:
            canvas = np.zeros((h, total_width), dtype=np.uint8)

        # 左图
        canvas[:, left_x0:left_x0 + left_img.shape[1]] = left_img

        # 右图 - 使用混合处理重叠区域
        overlap_start = max(right_x0, left_x0 + left_img.shape[1] - right_img.shape[1])
        overlap_end = min(right_x0 + right_img.shape[1], left_x0 + left_img.shape[1])

        # 非重叠区域直接复制
        canvas[:, :overlap_start] = left_img[:, :overlap_start - left_x0] if left_x0 < overlap_start else 0
        canvas[:, overlap_end:] = right_img[:, overlap_end - right_x0:] if right_x0 + right_img.shape[
            1] > overlap_end else 0

        # 重叠区域使用渐变混合
        if overlap_start < overlap_end:
            overlap_width = overlap_end - overlap_start
            for x in range(overlap_start, overlap_end):
                alpha = (x - overlap_start) / overlap_width
                if left_img.ndim == 3:
                    canvas[:, x] = (1 - alpha) * left_img[:, x - left_x0] + alpha * right_img[:, x - right_x0]
                else:
                    canvas[:, x] = ((1 - alpha) * left_img[:, x - left_x0].astype(float) +
                                    alpha * right_img[:, x - right_x0].astype(float)).astype(np.uint8)

        return canvas

    def perform_enhanced_stitching(self, left_img: np.ndarray, right_img: np.ndarray,
                                   mode: str = "scans", output_dir: str = "", folder_name: str = "") -> Tuple[
        np.ndarray, float, int, int, int, Dict]:
        """执行增强的拼接，返回结果和调试信息"""

        # 根据模式设置不同的相似度阈值
        if mode == "scans":
            similarity_threshold = 0.55  # 扫描图像使用较低阈值
        else:
            similarity_threshold = 0.60

        # 执行自适应匹配
        left_match_col, right_match_col, similarity, debug_data = self.adaptive_column_block_match(
            left_img, right_img, min_similarity=similarity_threshold, mode=mode
        )

        if similarity < similarity_threshold:
            logger.warning("匹配相似度较低: %.4f，尝试增强策略", similarity)

            # 尝试特征点匹配作为备选方案
            feature_match_result = self.feature_based_match(left_img, right_img, mode)
            if feature_match_result:
                left_match_col, right_match_col, similarity = feature_match_result
                debug_data['used_feature_matching'] = True

        # 验证最终匹配结果
        if not self.validate_match_region(left_img, right_img, left_match_col, right_match_col, mode):
            logger.warning("最终匹配点位置不合理，使用强制修正")
            h, w_left = left_img.shape[:2]
            _, w_right = right_img.shape[:2]

            if mode == "scans":
                left_match_col = w_left * 3 // 4
                right_match_col = w_right // 4
                similarity = 0.5

        # 创建调试图像
        if output_dir and folder_name:
            self.create_comprehensive_debug_images(
                left_img, right_img, left_match_col, right_match_col,
                debug_data.get('best_matches_per_block', [{}])[0].get('block_size', 15),
                debug_data, output_dir, folder_name
            )

        # 执行拼接
        result = self.enhanced_stitch_images(left_img, right_img, left_match_col, right_match_col)

        return result, similarity, left_match_col, right_match_col, \
            debug_data.get('best_matches_per_block', [{}])[0].get('block_size', 15), debug_data

    def feature_based_match(self, left_img: np.ndarray, right_img: np.ndarray, mode: str = "scans") -> Optional[
        Tuple[int, int, float]]:
        """基于特征的匹配作为备选方案"""
        try:
            # 转换为灰度图
            if len(left_img.shape) == 3:
                left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
                right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
            else:
                left_gray = left_img
                right_gray = right_img

            # 使用ORB特征
            orb = cv2.ORB_create(nfeatures=1000)
            kp1, des1 = orb.detectAndCompute(left_gray, None)
            kp2, des2 = orb.detectAndCompute(right_gray, None)

            if des1 is None or des2 is None:
                return None

            # 特征匹配
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)

            if len(matches) < 10:
                return None

            # 按距离排序
            matches = sorted(matches, key=lambda x: x.distance)

            # 计算平均偏移
            offsets = []
            h, w_left = left_img.shape[:2]
            _, w_right = right_img.shape[:2]

            for match in matches[:50]:  # 使用前50个最佳匹配
                pt1 = kp1[match.queryIdx].pt
                pt2 = kp2[match.trainIdx].pt
                offset = int(pt1[0] - pt2[0])
                offsets.append(offset)

            if offsets:
                avg_offset = int(np.mean(offsets))

                # 根据模式设置匹配点
                if mode == "scans":
                    left_col = w_left * 3 // 4  # 左图3/4位置
                    right_col = max(0, left_col - avg_offset)

                    # 确保右图匹配点在合理范围内
                    if right_col > w_right // 2:
                        right_col = w_right // 4
                else:
                    left_col = w_left // 2
                    right_col = max(0, left_col - avg_offset)

                return left_col, right_col, 0.6  # 默认相似度

        except Exception as e:
            logger.warning(f"特征匹配失败: {e}")

        return None


def stitch_pair_enhanced(img1_path: str, img2_path: str, output_path: str, mode: str = "scans"):
    """增强的图像对拼接"""
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        raise ValueError(f"无法读取图像: {img1_path} 或 {img2_path}")

    logger.info("原始图像尺寸 - 图像1: %s, 图像2: %s", img1.shape, img2.shape)

    folder_name = os.path.basename(output_path).replace('.', '_')
    output_dir = os.path.dirname(output_path)

    stitcher = EnhancedImageStitcher()

    # 尝试两种拼接方向
    results = []

    for direction, img_a, img_b in [("A", img1, img2), ("B", img2, img1)]:
        try:
            result, similarity, left_col, right_col, block_size, debug_data = stitcher.perform_enhanced_stitching(
                img_a, img_b, mode, output_dir, f"{folder_name}_{direction}"
            )

            width = result.shape[1]
            results.append({
                'direction': direction,
                'result': result,
                'similarity': similarity,
                'width': width,
                'left_col': left_col,
                'right_col': right_col,
                'block_size': block_size,
                'debug_data': debug_data
            })

            logger.info("方案%s - 宽度: %d, 相似度: %.4f", direction, width, similarity)

        except Exception as exc:
            logger.error("方案%s 失败: %s", direction, exc)
            continue

    if not results:
        raise ValueError("所有拼接方案均失败")

    # 选择最佳结果
    best_result = max(results, key=lambda x: (x['width'], x['similarity']))

    # 保存结果
    cv2.imwrite(output_path, best_result['result'])

    logger.info("拼接完成，输出: %s (方案: %s, 相似度: %.4f)",
                output_path, best_result['direction'], best_result['similarity'])

    return best_result


def batch_process_enhanced(zu_folder: str, output_suffix: str = "_merged_result.jpg", mode: str = "scans"):
    """批量处理增强版"""
    if not os.path.exists(zu_folder):
        raise FileNotFoundError(f"{zu_folder} 不存在")

    # 获取所有a文件和b文件
    a_files = {}
    b_files = {}

    for filename in os.listdir(zu_folder):
        if filename.endswith('a.bmp'):
            base_num = filename[:-5]
            a_files[base_num] = os.path.join(zu_folder, filename)
        elif filename.endswith('b.bmp'):
            base_num = filename[:-5]
            b_files[base_num] = os.path.join(zu_folder, filename)

    # 找到所有匹配的文件对
    valid_pairs = []
    for base_num in a_files:
        if base_num in b_files:
            valid_pairs.append((base_num, a_files[base_num], b_files[base_num]))

    if not valid_pairs:
        logger.warning("在 %s 中没有找到匹配的图片对 (如1a.bmp和1b.bmp)", zu_folder)
        return

    logger.info("找到 %d 对图片需要处理", len(valid_pairs))

    results_summary = []

    for base_num, img1_path, img2_path in sorted(valid_pairs, key=lambda x: x[0]):
        logger.info("处理图片对：%s", base_num)

        output_path = os.path.join(zu_folder, f"{base_num}{output_suffix}")

        try:
            result_info = stitch_pair_enhanced(img1_path, img2_path, output_path, mode=mode)

            results_summary.append({
                'pair': base_num,
                'success': True,
                'similarity': result_info['similarity'],
                'width': result_info['width'],
                'block_size': result_info['block_size'],
                'direction': result_info['direction']
            })

            logger.info("图片对 %s 拼接成功，输出: %s", base_num, output_path)

        except Exception as exc:
            logger.error("图片对 %s 拼接失败：%s", base_num, exc)
            results_summary.append({
                'pair': base_num,
                'success': False,
                'error': str(exc)
            })

    # 保存处理摘要
    summary_path = os.path.join(zu_folder, "stitching_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)

    logger.info("处理完成，摘要已保存: %s", summary_path)
    return results_summary


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    zu_folder = os.path.join(current_dir, "zu")
    try:
        logger.info("开始批量拼接...")
        batch_process_enhanced(zu_folder, mode="scans")
        logger.info("全部完成。")
    except Exception as exc:
        logger.exception("批量处理失败：%s", exc)