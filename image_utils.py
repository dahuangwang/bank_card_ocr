# -*- coding: utf-8 -*-
"""
image_utils.py - 图像处理与检测处理模块

包含使用 DBNet ONNX 模型检测银行卡号区域的核心类 DBNetDetector。
该类支持模型自动下载预处理、ONNX 推理调用及多边形截取后处理。
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import urllib.request
import os

try:
    import onnxruntime as ort
    import pyclipper
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False


class DBNetDetector:
    """
    基于 DBNet (ONNX) 的深度学习文本检测器。
    
    能够识别自然场景中的文本边界框。此处用于检测银行卡号 ROI。
    """
    
    # 一个通用的轻量级 DBNet ONNX 演示模型下载链接（作为备用）
    # 具体可替换为您自己训练或获取的在专业场景下的 onnx 模型
    DEFAULT_MODEL_URL = "https://github.com/MhLiao/DB/releases/download/v1.0/icdar2015_resnet18.onnx"

    def __init__(
        self,
        model_path: str = "",
        binary_thresh: float = 0.3,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.5,
        max_side_len: int = 736
    ):
        """
        初始化检测器。

        参数:
            model_path (str): DBNet .onnx 模型文件的路径。若为空或文件不存在则尝试自动下载示例模型。
            binary_thresh (float): 二值化阈值，用于从概率图中提取文本连通域。
            box_thresh (float): 文本框的最低置信度得分阈值。
            unclip_ratio (float): Vatti clipping 多边形向外扩展的比例（控制检测框紧凑度）。
            max_side_len (int): 图像送入推理前等比例缩放的最长边限制，须为 32 的倍数。
        """
        if not HAS_DEPENDENCIES:
            raise ImportError("检测失败: 缺少 `onnxruntime` 或 `pyclipper` 库。请先安装它们。")

        self.binary_thresh = binary_thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.max_side_len = max_side_len
        self.session = None

        if model_path:
            self.model_path = model_path
        else:
            # 默认保存在当前目录下
            self.model_path = os.path.join(os.path.dirname(__file__), "dbnet_default.onnx")

        # 尝试加载模型
        self._load_model()
        
    def _load_model(self):
        """加载 ONNX 模型，如不存在则抛出异常或提示。"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"未找到 DBNet 模型文件: {self.model_path}。")
        
        # 加载 ONNX Session，强制使用 CPU 运行
        self.session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        
    @staticmethod
    def load_image(image_path: str) -> Optional[np.ndarray]:
        """加载图像，兼容中文路径"""
        path = Path(image_path)
        if not path.exists():
            return None
        try:
            img_data = np.fromfile(str(path), dtype=np.uint8)
            return cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
        """
        图像预处理：按比例缩放到指定大小，并做 Normalize 处理。

        返回:
            tensor (np.ndarray): 形状为 [1, 3, H, W] 的浮点数组
            original_shape (Tuple[int, int]): 原始宽高 (w, h)
            resized_shape (Tuple[int, int]): 缩放后的宽高 (w, h)
        """
        h, w = img_bgr.shape[:2]
        
        # 1. 动态/静态维度缩放适配
        input_shape = self.session.get_inputs()[0].shape
        target_h, target_w = None, None
        
        if len(input_shape) >= 4:
            if isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
                target_h = input_shape[2]
                target_w = input_shape[3]
        
        if target_h is not None and target_w is not None:
            # 模型是固定静态尺寸 (比如 960x960)，强制缩放
            resize_h = target_h
            resize_w = target_w
        else:
            # 模型支持动态尺寸：等比例缩放限制最长边并保证宽高均为 32 的倍数
            scale = 1.0
            if max(h, w) > self.max_side_len:
                scale = self.max_side_len / max(h, w)
            resize_h = max(int(round(h * scale / 32) * 32), 32)
            resize_w = max(int(round(w * scale / 32) * 32), 32)
        
        img_resized = cv2.resize(img_bgr, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)
        
        # 2. 归一化 (使用 ImageNet 均值和方差)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_float = img_rgb.astype(np.float32) / 255.0
        
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_norm = (img_float - mean) / std
        
        # 3. 维度转换 [H, W, C] -> [C, H, W] -> [1, C, H, W]
        img_chw = img_norm.transpose((2, 0, 1))
        tensor = np.expand_dims(img_chw, axis=0).astype(np.float32)
        
        return tensor, (w, h), (resize_w, resize_h)

    def _box_score_fast(self, bitmap: np.ndarray, contour: np.ndarray) -> float:
        """快速计算多边形内部区域在概率图上的平均预测得分。"""
        h, w = bitmap.shape[:2]
        contour = contour.copy().reshape(-1, 2)
        xmin = np.clip(np.min(contour[:, 0]), 0, w - 1)
        xmax = np.clip(np.max(contour[:, 0]), 0, w - 1)
        ymin = np.clip(np.min(contour[:, 1]), 0, h - 1)
        ymax = np.clip(np.max(contour[:, 1]), 0, h - 1)

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        contour[:, 0] = contour[:, 0] - xmin
        contour[:, 1] = contour[:, 1] - ymin
        
        cv2.fillPoly(mask, [contour.astype(np.int32)], 1)
        return cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0]

    def _unclip(self, box: np.ndarray, unclip_ratio: float) -> np.ndarray:
        """使用 Vatti clipping 算法对文本轮廓进行外扩扩张。"""
        area = cv2.contourArea(box)
        length = cv2.arcLength(box, True)
        if length == 0:
            return np.array([])
            
        distance = area * unclip_ratio / length
        
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box.reshape(-1, 2).astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        
        if len(expanded) == 0:
            return np.array([])
        return np.array(expanded[0])

    def postprocess(self, prob_map: np.ndarray, ori_shape: Tuple[int, int], resized_shape: Tuple[int, int]) -> list:
        """
        后处理解析模型概率图并将坐标映射回原始图像大小。

        参数:
            prob_map: [H, W] 单通道浮点数组
            ori_shape: (w, h)
            resized_shape: (w, h)
            
        返回:
            boxes_list: 包含每个文本框四个顶点坐标的列表
        """
        segmentation = (prob_map > self.binary_thresh).astype(np.uint8)
        # 寻找连通域
        contours, _ = cv2.findContours(segmentation * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        resize_w, resize_h = resized_shape
        ori_w, ori_h = ori_shape
        scale_x = ori_w / resize_w
        scale_y = ori_h / resize_h
        
        boxes = []
        for contour in contours:
            # 去除太细小的碎片
            if cv2.contourArea(contour) < 10:
                continue
                
            # 基于概率图计算该连通域得分
            score = self._box_score_fast(prob_map, contour)
            if score < self.box_thresh:
                continue
                
            # 多边形近似与外扩
            epsilon = 0.005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if approx.shape[0] < 4:
                continue
                
            expanded = self._unclip(approx, self.unclip_ratio)
            if len(expanded) == 0:
                continue
                
            # 求外包矩形并获取四个顶点坐标
            rect = cv2.minAreaRect(expanded.reshape(-1, 2))
            box = cv2.boxPoints(rect)
            
            # 缩放坐标至原图
            box[:, 0] = np.clip(np.round(box[:, 0] * scale_x), 0, ori_w)
            box[:, 1] = np.clip(np.round(box[:, 1] * scale_y), 0, ori_h)
            boxes.append(box.astype(np.int32))
            
        return boxes

    def detect_card_number_region(
        self, img_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], np.ndarray]:
        """
        检测银行卡号区域ROI并返回裁剪好的图像。

        返回:
            cropped: 裁剪后的卡号区域图像
            bbox: (x, y, w, h)
            annotated: 带有所有检测框的供显示的图像
        """
        if self.session is None:
            return None, None, img_bgr.copy()
            
        annotated = img_bgr.copy()
        
        try:
            # 1. 预处理
            tensor, ori_shape, resized_shape = self.preprocess(img_bgr)
            
            # 2. 推理计算
            inputs = {self.session.get_inputs()[0].name: tensor}
            outs = self.session.run(None, inputs)
            prob_map = outs[0][0, 0, :, :] # 获取 [1, 1, H, W] 的概率切片
            
            # 3. 后处理解码出边界框
            boxes = self.postprocess(prob_map, ori_shape, resized_shape)
            
            if not boxes:
                return None, None, annotated
                
            # 4. 横向合并与先验评分
            # 银行卡号通常因带有空格而被切散。尝试将在同一水平线、距离较近的框合并。
            rects = []
            for box in boxes:
                cv2.drawContours(annotated, [box], 0, (0, 165, 255), 2)
                rects.append(cv2.boundingRect(box))
                
            merged_rects = []
            rects.sort(key=lambda r: r[0]) # 从左到右排序
            for r in rects:
                x, y, w, h = r
                merged = False
                for i, mr in enumerate(merged_rects):
                    mx, my, mw, mh = mr
                    # 如果这俩框 y 轴中心差不多（误差在高度一半内），且水平相近（差距不超过高度的2倍）
                    cy1, cy2 = y + h/2, my + mh/2
                    if abs(cy1 - cy2) < max(h, mh) * 0.5:
                        gap = x - (mx + mw)
                        if gap < max(h, mh) * 2.5:
                            # 合并为一个更大的外接框
                            new_x = min(x, mx)
                            new_y = min(y, my)
                            new_w = max(x + w, mx + mw) - new_x
                            new_h = max(y + h, my + mh) - new_y
                            merged_rects[i] = (new_x, new_y, new_w, new_h)
                            merged = True
                            break
                if not merged:
                    merged_rects.append(r)
            
            best_box = None
            best_score = -1
            ori_h, ori_w = img_bgr.shape[:2]
            
            for (x, y, w, h) in merged_rects:
                aspect_ratio = w / h if h > 0 else 0
                if aspect_ratio < 2.0:
                    continue
                    
                # 引入银行卡的几何与空间先验规律
                center_y = y + h / 2
                
                # 位置权重：银行名称或 Logo 总是处于卡片的上半部 ( < 40% )
                # 真实的卡号通常占据下半部的核心位置
                pos_weight = 1.0
                if center_y < ori_h * 0.40:
                    pos_weight = 0.05 # 强力惩罚上半部分的文本框
                elif center_y > ori_h * 0.85:
                    pos_weight = 0.5  # 小幅惩罚太底边的一些银联杂项字符
                    
                # 以 宽高比 * 绝对宽度 * 位置先验权重 来综合打分
                score = aspect_ratio * w * pos_weight
                if score > best_score:
                    best_score = score
                    best_box = (x, y, w, h)
                    
            # 5. 裁剪并高亮展示选中的卡号区域
            if best_box is not None:
                x, y, w, h = best_box
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
                
                # 适量外扩一点防止切字
                pad_x, pad_y = 5, 5
                ori_h, ori_w = img_bgr.shape[:2]
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(ori_w, x + w + pad_x)
                y2 = min(ori_h, y + h + pad_y)
                cropped = img_bgr[y1:y2, x1:x2].copy()
                
                return cropped, best_box, annotated
            else:
                return None, None, annotated
                
        except Exception as e:
            print(f"DBNet推理由于错误失败: {e}")
            return None, None, annotated

    @staticmethod
    def check_image_blur(image: np.ndarray, threshold: float = 100.0) -> tuple[bool, float]:
        """
        使用拉普拉斯方差检测图像模糊度。
        如果方差低于设定阈值，认定图片过度模糊。
        返回 (is_blurry: bool, variance: float)
        """
        if image is None or image.size == 0:
            return (True, 0.0)
            
        # 缩小图像能屏蔽掉部分高频噪点并加快计算，但这视需求而定。直接转灰度足够。
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        return (variance < threshold, float(variance))

    @staticmethod
    def resize_for_display(image: np.ndarray, max_width: int = 600, max_height: int = 400) -> np.ndarray:
        if image is None or image.size == 0:
            return np.zeros((max_height, max_width, 3), dtype=np.uint8)
        h, w = image.shape[:2]
        scale = min(max_width / w, max_height / h, 1.0)
        if scale < 1.0:
            return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return image.copy()

    @staticmethod
    def cv2_to_qimage(image: np.ndarray):
        from PyQt5.QtGui import QImage
        if image is None or image.size == 0:
            return QImage()
        if len(image.shape) == 2:
            h, w = image.shape
            bytes_per_line = w
            return QImage(image.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            return QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
