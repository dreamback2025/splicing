import os
import cv2
import numpy as np
import logging
import sys
from typing import Tuple, Optional

# Qt相关导入
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QTextEdit, QLabel, QWidget, QFileDialog,
                             QMessageBox, QProgressBar, QGroupBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QTextCursor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LogHandler(logging.Handler):
    """自定义日志处理器，用于在Qt界面显示日志"""

    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)
        self.text_widget.append(msg)
        self.text_widget.moveCursor(QTextCursor.End)


class StitchingThread(QThread):
    """拼接线程，避免界面卡顿"""
    progress_signal = pyqtSignal(int)
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, folder_path):
        super().__init__()
        self.folder_path = folder_path

    def run(self):
        try:
            self.log_signal.emit("开始批量拼接...")
            self.batch_process_files(self.folder_path, mode="scans")
            self.finished_signal.emit(True, f"处理完成！\n结果保存在: {self.folder_path}")
        except Exception as e:
            self.finished_signal.emit(False, f"处理失败：{str(e)}")

    def batch_process_files(self, zu_folder: str, output_suffix: str = "_merged_result.jpg", mode: str = "scans"):
        """批量处理zu文件夹内的图片对 (1a.bmp + 1b.bmp, 2a.bmp + 2b.bmp, 等等)"""
        if not os.path.exists(zu_folder):
            raise FileNotFoundError(f"{zu_folder} 不存在")

        # 获取所有a文件和b文件
        a_files = {}
        b_files = {}

        for filename in os.listdir(zu_folder):
            if filename.endswith('a.bmp'):
                base_num = filename[:-5]  # 去掉'a.bmp'得到数字部分
                a_files[base_num] = os.path.join(zu_folder, filename)
            elif filename.endswith('b.bmp'):
                base_num = filename[:-5]  # 去掉'b.bmp'得到数字部分
                b_files[base_num] = os.path.join(zu_folder, filename)

        # 找到所有匹配的文件对
        valid_pairs = []
        for base_num in a_files:
            if base_num in b_files:
                valid_pairs.append((base_num, a_files[base_num], b_files[base_num]))

        if not valid_pairs:
            self.log_signal.emit(f"在 {zu_folder} 中没有找到匹配的图片对 (如1a.bmp和1b.bmp)")
            return

        self.log_signal.emit(f"找到 {len(valid_pairs)} 对图片需要处理")

        total_pairs = len(valid_pairs)
        for idx, (base_num, img1_path, img2_path) in enumerate(sorted(valid_pairs, key=lambda x: x[0])):
            progress = int((idx + 1) / total_pairs * 100)
            self.progress_signal.emit(progress)

            self.log_signal.emit(f"处理图片对：{base_num}")
            output_path = os.path.join(zu_folder, f"{base_num}{output_suffix}")

            try:
                self.stitch_pair(img1_path, img2_path, output_path, mode=mode)
                self.log_signal.emit(f"图片对 {base_num} 拼接成功，输出: {output_path}")
            except Exception as exc:
                self.log_signal.emit(f"图片对 {base_num} 拼接失败：{exc}")

    def stitch_pair(self, img1_path: str, img2_path: str, output_path: str, mode: str = "scans"):
        """对同一文件夹内的两张图尝试两次拼接，择优保存"""
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        if img1 is None or img2 is None:
            raise ValueError(f"无法读取图像: {img1_path} 或 {img2_path}")
        self.log_signal.emit(f"原始图像尺寸 - 图像1: {img1.shape}, 图像2: {img2.shape}")

        folder_name = os.path.basename(output_path).replace('.', '_')
        output_dir = os.path.dirname(output_path)

        result_a, sim_a, left_col_a, right_col_a, block_a = self.perform_match_and_stitch(
            img1, img2, mode, output_dir, f"{folder_name}_A"
        )
        width_a = result_a.shape[1]

        result_b, sim_b, left_col_b, right_col_b, block_b = self.perform_match_and_stitch(
            img2, img1, mode, output_dir, f"{folder_name}_B"
        )
        width_b = result_b.shape[1]

        self.log_signal.emit(f"方案A宽度: {width_a}, 相似度: {sim_a:.4f} | 方案B宽度: {width_b}, 相似度: {sim_b:.4f}")

        if width_a > width_b or (width_a == width_b and sim_a >= sim_b):
            final_result = result_a
            final_left_col, final_right_col, final_block = left_col_a, right_col_a, block_a
            self.log_signal.emit("选择方案A作为最终拼接结果")
        else:
            final_result = result_b
            final_left_col, final_right_col, final_block = left_col_b, right_col_b, block_b
            self.log_signal.emit("选择方案B作为最终拼接结果")

        cv2.imwrite(output_path, final_result)
        self.log_signal.emit(
            f"拼接完成，输出: {output_path} (左列: {final_left_col}, 右列: {final_right_col}, 块宽: {final_block})")

    def perform_match_and_stitch(self, left_img: np.ndarray, right_img: np.ndarray,
                                 mode: str, output_dir: str, folder_name: str) -> Tuple[
        np.ndarray, float, int, int, int]:
        """执行一次匹配拼接，返回结果和相关指标"""
        min_width = min(left_img.shape[1], right_img.shape[1])
        dynamic_block = max(15, min_width // 40)
        if dynamic_block % 2 == 0:
            dynamic_block += 1

        if mode == "scans":
            similarity_threshold = 0.75
        else:
            similarity_threshold = 0.65

        left_match_col, right_match_col, similarity = self.small_column_block_match(
            left_img, right_img,
            block_size=dynamic_block,
            search_range=None
        )

        if similarity < similarity_threshold:
            self.log_signal.emit(f"初次匹配相似度较低: {similarity:.4f}, 尝试调整参数")
            retry_block = max(5, dynamic_block // 2)
            retry_range = right_img.shape[1]
            left_match_col, right_match_col, similarity = self.small_column_block_match(
                left_img, right_img,
                block_size=retry_block,
                search_range=retry_range
            )

        if similarity < similarity_threshold:
            raise ValueError(f"未找到合适的匹配位置，最高相似度: {similarity:.4f}")

        self.create_debug_images(left_img, right_img, left_match_col, right_match_col,
                                 block_size=dynamic_block, output_dir=output_dir, folder_name=folder_name)

        result = self.hard_stitch_images(left_img, right_img, left_match_col, right_match_col)
        return result, similarity, left_match_col, right_match_col, dynamic_block

    def small_column_block_match(self, left_img: np.ndarray, right_img: np.ndarray,
                                 block_size: int = 3, search_range: Optional[int] = None) -> Tuple[int, int, float]:
        """在左右图之间利用列块做 NCC 匹配"""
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
        block_size = min(block_size, w_left, w_right)
        if block_size < 1:
            raise ValueError("block_size 必须大于 0")

        left_block_start = max(0, (w_left - block_size) // 2)
        left_block_cols = list(range(left_block_start, left_block_start + block_size))
        best_left_col = left_block_cols[0]
        best_right_col = 0
        best_similarity = -1.0

        max_search = w_right - block_size + 1
        if max_search <= 0:
            raise ValueError("右图宽度不足以进行列块匹配")

        search_end = max_search if search_range is None else min(search_range, max_search)

        for candidate_pos in range(search_end):
            total_similarity = 0.0
            valid_pairs = 0
            for i, left_col_idx in enumerate(left_block_cols):
                right_col_idx = candidate_pos + i
                if right_col_idx < w_right:
                    similarity = self.normalized_cross_correlation(
                        left_gray[:, left_col_idx],
                        right_gray[:, right_col_idx]
                    )
                    total_similarity += similarity
                    valid_pairs += 1
            if valid_pairs > 0:
                avg_similarity = total_similarity / valid_pairs
                if avg_similarity > best_similarity:
                    best_similarity = avg_similarity
                    best_left_col = left_block_cols[0]
                    best_right_col = candidate_pos

        self.log_signal.emit(
            f"小列块匹配 - 块大小: {block_size}, 左图列: {best_left_col}, 右图列: {best_right_col}, 相似度: {best_similarity:.4f}"
        )
        return best_left_col, best_right_col, best_similarity

    def normalized_cross_correlation(self, col1: np.ndarray, col2: np.ndarray) -> float:
        """计算两个列向量的归一化互相关 (NCC)"""
        if col1.shape != col2.shape:
            min_height = min(col1.shape[0], col2.shape[0])
            col1 = col1[:min_height]
            col2 = col2[:min_height]
        col1_norm = (col1 - np.mean(col1)) / (np.std(col1) + 1e-8)
        col2_norm = (col2 - np.mean(col2)) / (np.std(col2) + 1e-8)
        return float(np.sum(col1_norm * col2_norm) / len(col1_norm))

    def create_debug_images(self, left_img: np.ndarray, right_img: np.ndarray,
                            left_match_col: int, right_match_col: int,
                            block_size: int, output_dir: str, folder_name: str):
        """保存调试图像，标记匹配列块"""
        debug_dir = os.path.join(output_dir, folder_name)
        os.makedirs(debug_dir, exist_ok=True)

        if len(left_img.shape) == 2:
            left_debug = cv2.cvtColor(left_img, cv2.COLOR_GRAY2BGR)
        else:
            left_debug = left_img.copy()
        if len(right_img.shape) == 2:
            right_debug = cv2.cvtColor(right_img, cv2.COLOR_GRAY2BGR)
        else:
            right_debug = right_img.copy()

        h, w = left_debug.shape[:2]
        for i in range(block_size):
            col_pos = left_match_col + i
            if col_pos < w:
                color = (0, 100 + 50 * i, 255 - 50 * i)
                cv2.line(left_debug, (col_pos, 0), (col_pos, h - 1), color, 3)  # 线宽改为3
        cv2.line(left_debug, (left_match_col, 0), (left_match_col, h - 1), (0, 0, 255), 3)

        h, w = right_debug.shape[:2]
        for i in range(block_size):
            col_pos = right_match_col + i
            if col_pos < w:
                color = (0, 100 + 50 * i, 255 - 50 * i)
                cv2.line(right_debug, (col_pos, 0), (col_pos, h - 1), color, 3)  # 线宽改为3
        cv2.line(right_debug, (right_match_col, 0), (right_match_col, h - 1), (0, 0, 255), 3)

        cv2.putText(left_debug, f"Block Size: {block_size}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(left_debug, f"Start Col: {left_match_col}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(right_debug, f"Match Start: {right_match_col}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        debug_img1_path = os.path.join(debug_dir, "debug_img1.jpg")
        debug_img2_path = os.path.join(debug_dir, "debug_img2.jpg")
        cv2.imwrite(debug_img1_path, left_debug)
        cv2.imwrite(debug_img2_path, right_debug)
        self.log_signal.emit(f"调试图像已保存: {debug_img1_path}, {debug_img2_path}")

    def hard_stitch_images(self, left_img: np.ndarray, right_img: np.ndarray,
                           left_match_col: int, right_match_col: int) -> np.ndarray:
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

        canvas[:, left_x0:left_x0 + left_img.shape[1]] = left_img
        canvas[:, right_x0:right_x0 + right_img.shape[1]] = right_img
        return canvas


class ImageStitcherGUI(QMainWindow):
    """图像拼接工具主界面"""

    def __init__(self):
        super().__init__()
        self.init_ui()
        self.stitching_thread = None

    def init_ui(self):
        self.setWindowTitle("图像拼接工具")
        self.setGeometry(100, 100, 800, 600)

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QVBoxLayout(central_widget)

        # 标题
        title_label = QLabel("图像拼接工具")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)

        # 控制区域
        control_group = QGroupBox("控制面板")
        control_layout = QVBoxLayout(control_group)

        # 文件夹选择区域
        folder_layout = QHBoxLayout()
        self.folder_label = QLabel("未选择文件夹")
        self.folder_label.setStyleSheet("border: 1px solid gray; padding: 5px;")
        self.folder_label.setMinimumHeight(30)

        select_btn = QPushButton("选择文件夹")
        select_btn.clicked.connect(self.select_folder)

        folder_layout.addWidget(QLabel("工作文件夹:"))
        folder_layout.addWidget(self.folder_label, 1)
        folder_layout.addWidget(select_btn)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)

        # 操作按钮
        button_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始拼接")
        self.start_btn.clicked.connect(self.start_stitching)
        self.start_btn.setEnabled(False)

        self.clear_btn = QPushButton("清空日志")
        self.clear_btn.clicked.connect(self.clear_log)

        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.clear_btn)
        button_layout.addStretch()

        control_layout.addLayout(folder_layout)
        control_layout.addWidget(self.progress_bar)
        control_layout.addLayout(button_layout)

        # 日志区域
        log_group = QGroupBox("处理日志")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_text)

        # 添加到主布局
        main_layout.addWidget(control_group)
        main_layout.addWidget(log_group, 1)

        # 设置日志处理器
        self.setup_logging()

    def setup_logging(self):
        """设置日志显示"""
        log_handler = LogHandler(self.log_text)
        log_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(log_handler)

    def select_folder(self):
        """选择文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择包含图片对的文件夹")
        if folder_path:
            self.folder_path = folder_path
            self.folder_label.setText(folder_path)
            self.start_btn.setEnabled(True)
            logger.info(f"已选择文件夹: {folder_path}")

    def start_stitching(self):
        """开始拼接处理"""
        if not hasattr(self, 'folder_path'):
            QMessageBox.warning(self, "警告", "请先选择文件夹")
            return

        self.start_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 创建并启动工作线程
        self.stitching_thread = StitchingThread(self.folder_path)
        self.stitching_thread.progress_signal.connect(self.update_progress)
        self.stitching_thread.log_signal.connect(self.append_log)
        self.stitching_thread.finished_signal.connect(self.stitching_finished)
        self.stitching_thread.start()

    def update_progress(self, value):
        """更新进度条"""
        self.progress_bar.setValue(value)

    def append_log(self, message):
        """添加日志消息"""
        logger.info(message)

    def stitching_finished(self, success, message):
        """拼接完成处理"""
        self.start_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

        if success:
            QMessageBox.information(self, "完成", message)
        else:
            QMessageBox.critical(self, "错误", message)

    def clear_log(self):
        """清空日志"""
        self.log_text.clear()


def main():
    """主函数"""
    app = QApplication(sys.argv)

    # 设置应用程序样式
    app.setStyle('Fusion')

    # 创建并显示主窗口
    window = ImageStitcherGUI()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()