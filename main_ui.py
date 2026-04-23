# -*- coding: utf-8 -*-
"""
main_ui.py - PyQt5 图形用户界面模块

该模块实现银行卡号识别系统的完整图形界面，包含：
1. 控制面板区（模型选择、参数调整、API Key 配置）
2. 图像操作区（上传、识别）
3. 结果展示区（原图预览、裁剪预览、卡号文本）
4. 结果保存功能

界面采用现代化深色主题设计，具有流畅的交互动画和视觉效果。
"""

import sys
import os
from datetime import datetime
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSlider, QSpinBox, QTextEdit,
    QFileDialog, QMessageBox, QGroupBox, QGridLayout, QLineEdit,
    QFrame, QSplitter, QCheckBox, QSizePolicy, QStatusBar,
    QProgressBar, QScrollArea, QGraphicsDropShadowEffect
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPropertyAnimation, QEasingCurve, QSize, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon, QPalette, QColor, QPainter, QLinearGradient

import cv2
import numpy as np

from image_utils import DBNetDetector
from ocr_api import OCRManager


# ============================================================
#  识别工作线程（避免 UI 卡顿）
# ============================================================
class RecognitionWorker(QThread):
    """
    后台识别线程。

    将耗时的 OCR 识别过程放到后台线程执行，避免阻塞 UI。

    信号:
        finished(str): 识别完成，携带识别结果文本
        error(str): 识别出错，携带错误信息
    """
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, ocr_manager: OCRManager, image: np.ndarray):
        super().__init__()
        self.ocr_manager = ocr_manager
        self.image = image

    def run(self):
        """执行识别任务"""
        try:
            result = self.ocr_manager.recognize(self.image)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ============================================================
#  自定义图像显示控件
# ============================================================
class ImageLabel(QLabel):
    """
    自定义图像显示标签。

    支持按比例缩放图像显示，并在无图像时显示占位提示文字。
    """

    def __init__(self, placeholder_text: str = "暂无图像", parent=None):
        super().__init__(parent)
        self._placeholder_text = placeholder_text
        self._pixmap = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("""
            ImageLabel {
                background-color: #1a1a2e;
                border: 2px dashed #3a3a5e;
                border-radius: 12px;
                color: #6c6c8a;
                font-size: 14px;
            }
        """)
        self.setText(self._placeholder_text)

    def set_image(self, image: np.ndarray):
        """
        设置要显示的图像。

        参数:
            image (np.ndarray): OpenCV BGR 格式图像
        """
        if image is None or image.size == 0:
            self._pixmap = None
            self.setText(self._placeholder_text)
            return

        qimage = DBNetDetector.cv2_to_qimage(image)
        self._pixmap = QPixmap.fromImage(qimage)
        self._update_display()

    def _update_display(self):
        """根据当前控件大小缩放并显示图像"""
        if self._pixmap and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            super().setPixmap(scaled)

    def resizeEvent(self, event):
        """窗口大小改变时重新缩放图像"""
        super().resizeEvent(event)
        self._update_display()

    def clear_image(self):
        """清除当前显示的图像"""
        self._pixmap = None
        self.clear()
        self.setText(self._placeholder_text)


# ============================================================
#  主窗口
# ============================================================
class MainWindow(QMainWindow):
    """
    银行卡号识别系统主窗口。

    集成控制面板、图像显示、结果展示和保存功能。
    """

    def __init__(self):
        super().__init__()

        # 核心组件
        self.image_processor = DBNetDetector()
        self.ocr_manager = OCRManager()

        # 状态变量
        self._original_image = None      # 原始图像 (ndarray)
        self._cropped_image = None        # 裁剪后的卡号区域 (ndarray)
        self._annotated_image = None      # 标注了检测框的图像 (ndarray)
        self._current_image_path = ""     # 当前加载的图像路径
        self._worker = None               # 后台识别线程

        # 初始化 UI
        self._init_ui()
        self._apply_stylesheet()

        # 状态栏
        self.statusBar().showMessage("✨ 就绪 - 请上传银行卡图像开始识别")

    def _init_ui(self):
        """构建完整的界面布局"""
        self.setWindowTitle("银行卡号智能识别系统")
        self.setMinimumSize(900, 600)  # 降低最小尺寸，提高灵活性
        self.resize(1360, 850)

        # 中心部件
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        # ========== 左侧控制面板 (带滚动条以支持小窗口) ==========
        self.control_scroll = QScrollArea()
        self.control_scroll.setWidgetResizable(True)
        self.control_scroll.setFrameShape(QFrame.NoFrame)
        self.control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.control_scroll.setFixedWidth(320)
        self.control_scroll.setObjectName("controlScroll")
        
        left_panel = self._create_control_panel()
        self.control_scroll.setWidget(left_panel)

        # ========== 右侧内容区 ==========
        right_panel = self._create_content_area()

        main_layout.addWidget(self.control_scroll)
        main_layout.addWidget(right_panel, 1)

    # ----------------------------------------------------------
    #  控制面板构建
    # ----------------------------------------------------------
    def _create_control_panel(self) -> QWidget:
        """创建左侧控制面板"""
        panel = QWidget()
        panel.setObjectName("controlPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # -- 标题 --
        title_label = QLabel("⚙  控制面板")
        title_label.setObjectName("panelTitle")
        layout.addWidget(title_label)

        # -- 模型选择组 --
        model_group = self._create_group("OCR 模型选择")
        model_layout = QVBoxLayout()

        self.model_combo = QComboBox()
        self.model_combo.setObjectName("modelCombo")
        for name in self.ocr_manager.available_engines:
            self.model_combo.addItem(name)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        model_layout.addWidget(self.model_combo)

        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        # -- 检测参数组 --
        detect_group = self._create_group("DBNet 检测参数")
        detect_layout = QGridLayout()
        detect_layout.setVerticalSpacing(10)
        detect_layout.setHorizontalSpacing(8)

        # 模型加载按钮
        row = 0
        self.btn_load_model = QPushButton("加载本地 ONNX 模型")
        self.btn_load_model.setObjectName("btnDetect") # 复用样式
        self.btn_load_model.setCursor(Qt.PointingHandCursor)
        self.btn_load_model.clicked.connect(self._on_load_onnx_model)
        detect_layout.addWidget(self.btn_load_model, row, 0, 1, 3)

        # 二值化阈值 (binary_thresh)
        row = 1
        detect_layout.addWidget(self._param_label("分割阈值"), row, 0)
        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(10, 90) # 0.1 to 0.9
        self.thresh_slider.setValue(int(self.image_processor.binary_thresh * 100))
        self.thresh_value_label = QLabel(f"{self.image_processor.binary_thresh:.2f}")
        self.thresh_value_label.setObjectName("valueLabel")
        self.thresh_value_label.setFixedWidth(36)
        self.thresh_slider.valueChanged.connect(self._on_thresh_changed)
        detect_layout.addWidget(self.thresh_slider, row, 1)
        detect_layout.addWidget(self.thresh_value_label, row, 2)

        # Box分数阈值 (box_thresh)
        row = 2
        detect_layout.addWidget(self._param_label("边框阈值"), row, 0)
        self.box_thresh_slider = QSlider(Qt.Horizontal)
        self.box_thresh_slider.setRange(10, 90)
        self.box_thresh_slider.setValue(int(self.image_processor.box_thresh * 100))
        self.box_thresh_label = QLabel(f"{self.image_processor.box_thresh:.2f}")
        self.box_thresh_label.setObjectName("valueLabel")
        self.box_thresh_label.setFixedWidth(36)
        self.box_thresh_slider.valueChanged.connect(self._on_box_thresh_changed)
        detect_layout.addWidget(self.box_thresh_slider, row, 1)
        detect_layout.addWidget(self.box_thresh_label, row, 2)

        # 多边形外扩比例 (unclip_ratio)
        row = 3
        detect_layout.addWidget(self._param_label("外扩比例"), row, 0)
        self.unclip_slider = QSlider(Qt.Horizontal)
        self.unclip_slider.setRange(10, 30) # 1.0 to 3.0
        self.unclip_slider.setValue(int(self.image_processor.unclip_ratio * 10))
        self.unclip_label = QLabel(f"{self.image_processor.unclip_ratio:.1f}")
        self.unclip_label.setObjectName("valueLabel")
        self.unclip_label.setFixedWidth(36)
        self.unclip_slider.valueChanged.connect(self._on_unclip_changed)
        detect_layout.addWidget(self.unclip_slider, row, 1)
        detect_layout.addWidget(self.unclip_label, row, 2)

        detect_group.setLayout(detect_layout)
        layout.addWidget(detect_group)

        # -- 操作按钮组 --
        action_group = self._create_group("图像操作")
        action_layout = QVBoxLayout()
        action_layout.setSpacing(10)

        self.btn_upload = QPushButton("  上传图像")
        self.btn_upload.setObjectName("btnUpload")
        self.btn_upload.setCursor(Qt.PointingHandCursor)
        self.btn_upload.clicked.connect(self._on_upload_image)
        action_layout.addWidget(self.btn_upload)

        self.btn_detect = QPushButton("  仅检测（裁剪卡号区域）")
        self.btn_detect.setObjectName("btnDetect")
        self.btn_detect.setCursor(Qt.PointingHandCursor)
        self.btn_detect.clicked.connect(self._on_detect_only)
        action_layout.addWidget(self.btn_detect)

        self.btn_recognize = QPushButton("  开始识别")
        self.btn_recognize.setObjectName("btnRecognize")
        self.btn_recognize.setCursor(Qt.PointingHandCursor)
        self.btn_recognize.clicked.connect(self._on_start_recognition)
        action_layout.addWidget(self.btn_recognize)

        # 进度指示器
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("progressBar")
        self.progress_bar.setRange(0, 0)  # 不确定进度
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        action_layout.addWidget(self.progress_bar)

        action_group.setLayout(action_layout)
        layout.addWidget(action_group)

        # -- 保存按钮 --
        self.btn_save = QPushButton("  保存结果")
        self.btn_save.setObjectName("btnSave")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.clicked.connect(self._on_save_result)
        layout.addWidget(self.btn_save)

        layout.addStretch()

        # -- 底部信息 --
        info_label = QLabel("银行卡号智能识别系统 v1.0\n基于深度学习的银行卡号识别")
        info_label.setObjectName("infoLabel")
        info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(info_label)

        return panel

    # ----------------------------------------------------------
    #  内容区构建
    # ----------------------------------------------------------
    def _create_content_area(self) -> QWidget:
        """创建右侧内容展示区"""
        content = QWidget()
        content.setObjectName("contentArea")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # -- 标题栏 --
        header = QLabel("  银行卡号智能识别系统")
        header.setObjectName("mainTitle")
        layout.addWidget(header)

        # -- 图像对比显示区 --
        image_frame = QFrame()
        image_frame.setObjectName("imageFrame")
        image_layout = QHBoxLayout(image_frame)
        image_layout.setContentsMargins(12, 12, 12, 12)
        image_layout.setSpacing(16)

        # 左：原图/标注图
        original_container = QVBoxLayout()
        original_title = QLabel("原图 / 检测结果")
        original_title.setObjectName("imageTitle")
        original_title.setAlignment(Qt.AlignCenter)
        self.original_display = ImageLabel("请上传银行卡图像")
        original_container.addWidget(original_title)
        original_container.addWidget(self.original_display, 1)

        # 右：裁剪区域
        cropped_container = QVBoxLayout()
        cropped_title = QLabel("裁剪的卡号区域")
        cropped_title.setObjectName("imageTitle")
        cropped_title.setAlignment(Qt.AlignCenter)
        self.cropped_display = ImageLabel("等待检测...")
        cropped_container.addWidget(cropped_title)
        cropped_container.addWidget(self.cropped_display, 1)

        image_layout.addLayout(original_container, 1)
        image_layout.addLayout(cropped_container, 1)
        layout.addWidget(image_frame, 1)

        # -- 结果展示区 --
        result_frame = QFrame()
        result_frame.setObjectName("resultFrame")
        result_layout = QVBoxLayout(result_frame)
        result_layout.setContentsMargins(16, 12, 16, 12)
        result_layout.setSpacing(8)

        result_header = QHBoxLayout()
        result_title = QLabel("识别结果")
        result_title.setObjectName("resultTitle")
        result_header.addWidget(result_title)

        self.result_status = QLabel("")
        self.result_status.setObjectName("resultStatus")
        result_header.addStretch()
        result_header.addWidget(self.result_status)
        result_layout.addLayout(result_header)

        # 可编辑文本框
        self.result_text = QTextEdit()
        self.result_text.setObjectName("resultText")
        self.result_text.setPlaceholderText("识别结果将显示在这里...\n您可以手动编辑修正卡号。")
        self.result_text.setMaximumHeight(100)
        result_layout.addWidget(self.result_text)

        # 图像路径显示
        path_layout = QHBoxLayout()
        path_label = QLabel("图像路径:")
        path_label.setObjectName("pathLabel")
        self.path_display = QLineEdit()
        self.path_display.setObjectName("pathDisplay")
        self.path_display.setReadOnly(True)
        self.path_display.setPlaceholderText("尚未加载图像...")
        path_layout.addWidget(path_label)
        path_layout.addWidget(self.path_display, 1)
        result_layout.addLayout(path_layout)

        layout.addWidget(result_frame)

        return content

    # ----------------------------------------------------------
    #  UI 辅助方法
    # ----------------------------------------------------------
    def _create_group(self, title: str) -> QGroupBox:
        """创建带标题的分组框"""
        group = QGroupBox(title)
        group.setObjectName("paramGroup")
        return group

    def _param_label(self, text: str) -> QLabel:
        """创建参数标签"""
        label = QLabel(text)
        label.setObjectName("paramLabel")
        label.setFixedWidth(76)
        return label

    # ----------------------------------------------------------
    #  参数变更回调（PyQt5 兼容写法，不使用行内 lambda setattr）
    # ----------------------------------------------------------
    def _on_thresh_changed(self, v):
        val = v / 100.0
        self.image_processor.binary_thresh = val
        self.thresh_value_label.setText(f"{val:.2f}")

    def _on_box_thresh_changed(self, v):
        val = v / 100.0
        self.image_processor.box_thresh = val
        self.box_thresh_label.setText(f"{val:.2f}")

    def _on_unclip_changed(self, v):
        val = v / 10.0
        self.image_processor.unclip_ratio = val
        self.unclip_label.setText(f"{val:.1f}")

    def _on_load_onnx_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 DBNet ONNX 模型",
            "",
            "ONNX 模型文件 (*.onnx);;所有文件 (*)"
        )
        if file_path:
            try:
                self.image_processor = DBNetDetector(model_path=file_path)
                success_msg = f"成功加载自定义模型: {Path(file_path).name}"
                self.statusBar().showMessage(f"✅ {success_msg}")
                # 在结果页面打印加载成功
                self.result_text.setTextColor(QColor("#4ade80"))
                self.result_text.append(f"\n[{datetime.now().strftime('%H:%M:%S')}] {success_msg}")
                self.result_text.setTextColor(QColor("#fbbf24")) # 恢复黄色
            except Exception as e:
                QMessageBox.critical(self, "❌ 加载失败", f"无法加载模型:\n{e}")

    # ----------------------------------------------------------
    #  事件处理方法
    # ----------------------------------------------------------
    def _on_model_changed(self, engine_name: str):
        """
        模型切换事件处理。

        参数:
            engine_name (str): 选中的引擎名称
        """
        self.ocr_manager.set_engine(engine_name)

        self.statusBar().showMessage(f"已切换至: {engine_name}")

    def _on_upload_image(self):
        """上传图像按钮点击事件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择银行卡图像",
            "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;所有文件 (*)"
        )

        if not file_path:
            return

        # 加载图像
        image = DBNetDetector.load_image(file_path)
        if image is None:
            QMessageBox.warning(
                self, "加载失败",
                f"无法加载图像文件:\n{file_path}\n\n请确认文件格式正确且未损坏。"
            )
            return

        # 预防性拦截：模糊度检测
        is_blurry, variance = DBNetDetector.check_image_blur(image, threshold=100.0)
        if is_blurry:
            QMessageBox.warning(
                self, "图像质量过低",
                f"系统检测到该图片由于手抖或对焦失败导致严重模糊 (清晰算子: {variance:.1f} < 100.0)。\n继续识别可能会产生错误。\n\n请重新拍摄后再上传！"
            )
            return

        self._original_image = image
        self._current_image_path = file_path
        self._cropped_image = None
        self._annotated_image = None

        # 显示原图
        self.original_display.set_image(image)
        self.cropped_display.clear_image()
        self.result_text.clear()

        # 更新路径显示
        self.path_display.setText(file_path)

        # 更新状态
        h, w = image.shape[:2]
        self.statusBar().showMessage(
            f"图像已加载: {Path(file_path).name} ({w}x{h})"
        )
        self.result_status.setText("")

    def _on_detect_only(self):
        """仅执行检测阶段（不调 OCR API）"""
        if self._original_image is None:
            QMessageBox.information(
                self, "提示",
                "请先上传银行卡图像！\n\n点击「上传图像」按钮选择图片。"
            )
            return

        self.statusBar().showMessage("正在检测卡号区域...")

        # 执行检测
        cropped, bbox, annotated = self.image_processor.detect_card_number_region(
            self._original_image
        )

        self._annotated_image = annotated
        self._cropped_image = cropped

        # 显示检测结果
        self.original_display.set_image(annotated)

        if cropped is not None:
            self.cropped_display.set_image(cropped)
            self.statusBar().showMessage(
                f"检测成功！卡号区域: ({bbox[0]}, {bbox[1]}) "
                f"尺寸: {bbox[2]}x{bbox[3]}"
            )
            self.result_status.setText("区域检测成功")
            self.result_status.setStyleSheet("color: #4ade80; font-weight: bold;")
        else:
            self.cropped_display.clear_image()
            self.statusBar().showMessage("未检测到卡号区域，请尝试调整检测参数")
            self.result_status.setText("未检测到卡号区域")
            self.result_status.setStyleSheet("color: #fbbf24; font-weight: bold;")
            QMessageBox.warning(
                self, "检测失败",
                "未能检测到银行卡号区域。\n\n"
                "建议调整检测参数：\n"
                "- 降低二值化阈值\n"
                "- 调整形态学核的宽度和高度\n"
                "- 切换自适应二值化模式"
            )

    def _on_start_recognition(self):
        """开始完整的检测 + 识别流程"""
        if self._original_image is None:
            QMessageBox.information(
                self, "提示",
                "请先上传银行卡图像！\n\n点击「上传图像」按钮选择图片。"
            )
            return

        # 阶段一：检测
        self.statusBar().showMessage("阶段 1/2: 正在检测卡号区域...")
        self.progress_bar.setVisible(True)

        cropped, bbox, annotated = self.image_processor.detect_card_number_region(
            self._original_image
        )

        self._annotated_image = annotated
        self._cropped_image = cropped
        self.original_display.set_image(annotated)

        if cropped is None:
            self.progress_bar.setVisible(False)
            self.cropped_display.clear_image()
            self.statusBar().showMessage("检测失败，无法进入识别阶段")
            self.result_status.setText("检测失败")
            self.result_status.setStyleSheet("color: #f87171; font-weight: bold;")
            QMessageBox.warning(
                self, "检测失败",
                "未能检测到银行卡号区域，无法进入识别阶段。\n\n"
                "请调整检测参数后重试。"
            )
            return

        self.cropped_display.set_image(cropped)

        # 阶段二：识别（后台线程）
        self.statusBar().showMessage("阶段 2/2: 正在调用 OCR 识别...")
        self._set_buttons_enabled(False)

        self._worker = RecognitionWorker(self.ocr_manager, cropped)
        self._worker.finished.connect(self._on_recognition_finished)
        self._worker.error.connect(self._on_recognition_error)
        self._worker.start()

    def _on_recognition_finished(self, result: str):
        """识别成功回调"""
        self.progress_bar.setVisible(False)
        self._set_buttons_enabled(True)

        self.result_text.setText(result)
        self.statusBar().showMessage("识别完成！")
        self.result_status.setText("识别成功")
        self.result_status.setStyleSheet("color: #4ade80; font-weight: bold;")

    def _on_recognition_error(self, error_msg: str):
        """识别失败回调"""
        self.progress_bar.setVisible(False)
        self._set_buttons_enabled(True)

        self.statusBar().showMessage("识别失败")
        self.result_status.setText("识别失败")
        self.result_status.setStyleSheet("color: #f87171; font-weight: bold;")

        QMessageBox.critical(
            self, "识别失败",
            f"OCR 识别过程出错：\n\n{error_msg}"
        )

    def _on_save_result(self):
        """保存识别结果到文本文件"""
        result_text = self.result_text.toPlainText().strip()
        if not result_text and not self._current_image_path:
            QMessageBox.information(
                self, "提示",
                "暂无可保存的内容。\n请先完成识别操作。"
            )
            return

        # 选择保存路径
        default_name = f"银行卡识别结果_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存识别结果",
            default_name,
            "文本文件 (*.txt);;所有文件 (*)"
        )

        if not save_path:
            return

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\n")
                f.write("  银行卡号智能识别系统 - 识别结果报告\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"图像路径: {self._current_image_path}\n")
                f.write(f"使用模型: {self.ocr_manager.current_engine_name}\n\n")
                f.write("-" * 50 + "\n")
                f.write(f"识别卡号: {result_text}\n")
                f.write("-" * 50 + "\n")

            self.statusBar().showMessage(f"结果已保存至: {save_path}")
            QMessageBox.information(
                self, "保存成功",
                f"识别结果已保存到:\n{save_path}"
            )
        except Exception as e:
            QMessageBox.critical(
                self, "保存失败",
                f"文件保存失败:\n{e}"
            )

    def _set_buttons_enabled(self, enabled: bool):
        """设置操作按钮的可用状态"""
        self.btn_upload.setEnabled(enabled)
        self.btn_detect.setEnabled(enabled)
        self.btn_recognize.setEnabled(enabled)
        self.btn_save.setEnabled(enabled)

    # ----------------------------------------------------------
    #  样式表
    # ----------------------------------------------------------
    def _apply_stylesheet(self):
        """应用现代化深色主题样式"""
        self.setStyleSheet("""
            /* ===== 全局 ===== */
            QMainWindow {
                background-color: #0f0f1a;
            }
            QWidget {
                color: #e2e8f0;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 13px;
            }

            /* ===== 侧边栏滚动区域 ===== */
            #controlScroll {
                background-color: #16162a;
                border: 1px solid #2a2a4a;
                border-radius: 16px;
            }
            #controlPanel {
                background-color: #16162a;
            }
            #panelTitle {
                font-size: 18px;
                font-weight: bold;
                color: #c4b5fd;
                padding: 8px 0 4px 4px;
            }

            /* ===== 参数分组 ===== */
            QGroupBox#paramGroup {
                background-color: #1e1e38;
                border: 1px solid #2e2e52;
                border-radius: 12px;
                margin-top: 14px;
                padding: 16px 10px 10px 10px;
                font-weight: bold;
                color: #a5b4fc;
            }
            QGroupBox#paramGroup::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 2px 12px;
                background-color: #2e2e52;
                border-radius: 6px;
                color: #c4b5fd;
            }

            /* ===== 参数标签 ===== */
            #paramLabel {
                color: #94a3b8;
                font-size: 12px;
                font-weight: normal;
            }
            #valueLabel {
                color: #a5b4fc;
                font-weight: bold;
                font-size: 13px;
                min-width: 30px;
                qproperty-alignment: AlignCenter;
            }

            /* ===== 滑动条 ===== */
            QSlider::groove:horizontal {
                height: 6px;
                background: #2a2a4a;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #818cf8, stop:1 #6366f1
                );
                width: 16px;
                height: 16px;
                margin: -5px 0;
                border-radius: 8px;
                border: 2px solid #4f46e5;
            }
            QSlider::handle:horizontal:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #a5b4fc, stop:1 #818cf8
                );
                border-color: #6366f1;
            }
            QSlider::sub-page:horizontal {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #6366f1, stop:1 #818cf8
                );
                border-radius: 3px;
            }

            /* ===== 下拉菜单 ===== */
            QComboBox#modelCombo {
                background-color: #1e1e38;
                border: 1px solid #3a3a5e;
                border-radius: 8px;
                padding: 8px 12px;
                color: #e2e8f0;
                font-size: 13px;
            }
            QComboBox#modelCombo:hover {
                border-color: #6366f1;
            }
            QComboBox#modelCombo::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox#modelCombo QAbstractItemView {
                background-color: #1e1e38;
                border: 1px solid #3a3a5e;
                border-radius: 8px;
                selection-background-color: #4f46e5;
                color: #e2e8f0;
                padding: 4px;
            }

            /* ===== 输入框 ===== */
            QLineEdit#apiKeyInput, QLineEdit#pathDisplay {
                background-color: #1a1a2e;
                border: 1px solid #3a3a5e;
                border-radius: 8px;
                padding: 8px 12px;
                color: #e2e8f0;
                font-size: 13px;
            }
            QLineEdit#apiKeyInput:focus {
                border-color: #6366f1;
            }

            /* ===== SpinBox ===== */
            QSpinBox {
                background-color: #1a1a2e;
                border: 1px solid #3a3a5e;
                border-radius: 8px;
                padding: 6px 10px;
                color: #e2e8f0;
            }
            QSpinBox:focus {
                border-color: #6366f1;
            }

            /* ===== 复选框 ===== */
            QCheckBox#adaptiveCheck {
                color: #94a3b8;
                font-weight: normal;
                spacing: 8px;
            }
            QCheckBox#adaptiveCheck::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #3a3a5e;
                background-color: #1a1a2e;
            }
            QCheckBox#adaptiveCheck::indicator:checked {
                background-color: #6366f1;
                border-color: #818cf8;
            }

            /* ===== 按钮通用 ===== */
            QPushButton {
                border: none;
                border-radius: 10px;
                padding: 12px 20px;
                font-size: 14px;
                font-weight: bold;
                color: white;
            }

            /* 上传按钮 */
            #btnUpload {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #3b82f6, stop:1 #2563eb
                );
            }
            #btnUpload:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #60a5fa, stop:1 #3b82f6
                );
            }
            #btnUpload:pressed {
                background: #1d4ed8;
            }
            #btnUpload:disabled {
                background: #374151;
                color: #6b7280;
            }

            /* 检测按钮 */
            #btnDetect {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #8b5cf6, stop:1 #7c3aed
                );
            }
            #btnDetect:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #a78bfa, stop:1 #8b5cf6
                );
            }
            #btnDetect:pressed {
                background: #6d28d9;
            }
            #btnDetect:disabled {
                background: #374151;
                color: #6b7280;
            }

            /* 识别按钮 */
            #btnRecognize {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #10b981, stop:1 #059669
                );
                font-size: 15px;
                padding: 14px 20px;
            }
            #btnRecognize:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #34d399, stop:1 #10b981
                );
            }
            #btnRecognize:pressed {
                background: #047857;
            }
            #btnRecognize:disabled {
                background: #374151;
                color: #6b7280;
            }

            /* 保存按钮 */
            #btnSave {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f59e0b, stop:1 #d97706
                );
            }
            #btnSave:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #fbbf24, stop:1 #f59e0b
                );
            }
            #btnSave:pressed {
                background: #b45309;
            }
            #btnSave:disabled {
                background: #374151;
                color: #6b7280;
            }

            /* ===== 进度条 ===== */
            QProgressBar#progressBar {
                background-color: #1e1e38;
                border: none;
                border-radius: 2px;
            }
            QProgressBar#progressBar::chunk {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #6366f1, stop:0.5 #a78bfa, stop:1 #6366f1
                );
                border-radius: 2px;
            }

            /* ===== 内容区域 ===== */
            #contentArea {
                background-color: transparent;
            }
            #mainTitle {
                font-size: 24px;
                font-weight: bold;
                color: #c4b5fd;
                padding: 4px 0 8px 4px;
            }

            /* ===== 图像展示区 ===== */
            #imageFrame {
                background-color: #16162a;
                border: 1px solid #2a2a4a;
                border-radius: 16px;
            }
            #imageTitle {
                color: #a5b4fc;
                font-size: 14px;
                font-weight: bold;
                padding: 4px;
            }

            /* ===== 结果区域 ===== */
            #resultFrame {
                background-color: #16162a;
                border: 1px solid #2a2a4a;
                border-radius: 16px;
            }
            #resultTitle {
                font-size: 16px;
                font-weight: bold;
                color: #c4b5fd;
            }
            #resultStatus {
                font-size: 13px;
            }

            /* 结果文本框 */
            QTextEdit#resultText {
                background-color: #1a1a2e;
                border: 2px solid #2e2e52;
                border-radius: 10px;
                padding: 12px;
                color: #fbbf24;
                font-size: 20px;
                font-weight: bold;
                font-family: "Consolas", "Courier New", monospace;
            }
            QTextEdit#resultText:focus {
                border-color: #6366f1;
            }

            /* 路径标签 */
            #pathLabel {
                color: #94a3b8;
                font-size: 12px;
            }
            #pathDisplay {
                font-size: 12px;
                color: #64748b;
            }

            /* ===== 底部信息 ===== */
            #infoLabel {
                color: #4a4a6a;
                font-size: 11px;
                padding: 8px;
            }

            /* ===== 状态栏 ===== */
            QStatusBar {
                background-color: #0f0f1a;
                color: #94a3b8;
                border-top: 1px solid #2a2a4a;
                font-size: 12px;
                padding: 4px 12px;
            }

            /* ===== 消息框 ===== */
            QMessageBox {
                background-color: #1e1e38;
            }
            QMessageBox QLabel {
                color: #e2e8f0;
                font-size: 13px;
            }
            QMessageBox QPushButton {
                background: #4f46e5;
                padding: 8px 24px;
                border-radius: 8px;
                min-width: 80px;
            }
            QMessageBox QPushButton:hover {
                background: #6366f1;
            }

            /* ===== 滚动条 ===== */
            QScrollBar:vertical {
                background: #16162a;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #3a3a5e;
                border-radius: 4px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover {
                background: #4a4a6e;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
        """)
