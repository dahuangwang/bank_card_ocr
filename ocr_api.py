# -*- coding: utf-8 -*-
"""
ocr_api.py - OCR API 调用模块

该模块封装了不同 OCR 识别后端的调用逻辑，包括：
1. 阿里云百炼 OCR 模型 API 调用
2. 本地测试模式（模拟返回）

所有函数接收裁剪后的银行卡号区域图像，返回识别出的卡号文本字符串。
"""

import base64
import re
import requests
import numpy as np
import cv2
from pathlib import Path
import configparser


class OCREngine:
    """OCR 引擎基类，定义统一接口"""

    def recognize(self, image: np.ndarray) -> str:
        """
        对裁剪后的卡号区域图像进行文字识别。

        参数:
            image (np.ndarray): OpenCV 格式的 BGR 图像（已裁剪的卡号区域）

        返回:
            str: 识别出的银行卡号文本
        """
        raise NotImplementedError("子类必须实现 recognize 方法")

    @staticmethod
    def _image_to_base64(image: np.ndarray) -> str:
        """
        将 OpenCV 图像编码为 Base64 字符串。

        参数:
            image (np.ndarray): OpenCV 格式的 BGR 图像

        返回:
            str: Base64 编码的图像字符串
        """
        success, buffer = cv2.imencode('.png', image)
        if not success:
            raise ValueError("图像编码失败，无法转换为 PNG 格式")
        return base64.b64encode(buffer).decode('utf-8')

    @staticmethod
    def _extract_card_number(text: str) -> str:
        """
        从识别文本中提取银行卡号（仅保留数字和空格）。

        参数:
            text (str): OCR 返回的原始文本

        返回:
            str: 清理后的卡号字符串（每4位一组，空格分隔）
        """
        # 提取所有数字
        import re
        digits = re.findall(r'\d', text)
        card_number = ''.join(digits)

        # 校验：银行卡号通常 16-19 位（部分旧卡 13 位）
        # 如果长度不符，通常是由于图像模糊、遮挡或非银行卡导致识别异常
        if 13 <= len(card_number) <= 19:
            formatted = ' '.join(
                card_number[i:i + 4] for i in range(0, len(card_number), 4)
            )
            return formatted

        # 如果结果不符合银行卡号特征，返回提示信息
        return "⚠️ 识别结果不符合银行卡号格式，可能图像模糊或拍摄角度不佳，请重新上传。"


class LocalTestEngine(OCREngine):
    """
    本地测试模式引擎。

    不调用任何外部 API，使用 OpenCV 进行简单的数字特征分析，
    返回模拟识别结果，便于在无网络环境下调试界面和流程。
    """

    def recognize(self, image: np.ndarray) -> str:
        """
        本地模式：对图像进行简单分析并返回模拟卡号。

        参数:
            image (np.ndarray): 裁剪后的卡号区域图像

        返回:
            str: 模拟生成的银行卡号文本
        """
        # 使用图像的像素统计信息生成确定性的模拟卡号
        if image is None or image.size == 0:
            return "[本地测试] 图像为空"

        # 灰度化后计算像素均值，用于生成伪卡号(每次相同图像结果一致)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        h, w = gray.shape[:2]
        mean_val = int(np.mean(gray))
        std_val = int(np.std(gray))

        # 根据图像统计值生成一个16位模拟卡号
        seed = (mean_val * 1000 + std_val * 100 + h * 10 + w) % (10 ** 16)
        fake_number = str(seed).zfill(16)
        formatted = ' '.join(fake_number[i:i + 4] for i in range(0, 16, 4))

        return f"[本地测试模式] {formatted}"


class AliyunBailianOCR(OCREngine):
    """
    阿里云百炼 OCR 引擎。

    通过调用阿里云百炼平台的 OCR 大模型 API，对银行卡卡号区域进行精确识别。
    需要用户提供有效的 API Key。
    """

    # 阿里云百炼 API 端点
    API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

    def __init__(self, api_key: str = ""):
        """
        初始化阿里云百炼 OCR 引擎。

        参数:
            api_key (str): 阿里云百炼平台的 API Key
        """
        self.api_key = api_key
        self.model = "qwen-vl-ocr"  # 通义千问 VL OCR 模型
        self.timeout = 30  # 请求超时时间（秒）

    def set_api_key(self, api_key: str):
        """设置 API Key"""
        self.api_key = api_key

    def recognize(self, image: np.ndarray) -> str:
        """
        调用阿里云百炼 OCR API 识别银行卡号。

        参数:
            image (np.ndarray): 裁剪后的卡号区域图像 (BGR 格式)

        返回:
            str: 识别出的银行卡号文本

        异常:
            ConnectionError: 网络连接失败
            TimeoutError: 请求超时
            ValueError: API Key 未配置或 API 返回错误
        """
        if not self.api_key:
            raise ValueError("请先配置阿里云百炼 API Key！\n"
                             "可在控制面板中输入您的 API Key。")

        # 将图像编码为 base64
        img_base64 = self._image_to_base64(image)
        data_uri = f"data:image/png;base64,{img_base64}"

        # 构建请求头
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # 构建请求体 (兼容 OpenAI 格式)
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri},
                            "min_pixels": 28 * 28 * 4,
                            "max_pixels": 28 * 28 * 1280
                        },
                        {
                            "type": "text",
                            "text": "Read all the text in the image."
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "top_p": 0.1
        }

        try:
            response = requests.post(
                self.API_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()

        except requests.exceptions.Timeout:
            raise TimeoutError(f"API 请求超时（超过 {self.timeout} 秒），请检查网络连接。")
        except requests.exceptions.ConnectionError:
            raise ConnectionError("无法连接到阿里云百炼服务器，请检查网络连接。")
        except requests.exceptions.HTTPError as e:
            status = response.status_code
            if status == 401:
                raise ValueError("API Key 无效或已过期，请检查配置。")
            elif status == 429:
                raise ValueError("API 请求过于频繁，请稍后重试。")
            else:
                raise ValueError(f"API 请求失败 (HTTP {status}): {e}")

        # 解析响应 JSON
        try:
            result = response.json()
            # 提取模型返回的文本内容
            content = result["choices"][0]["message"]["content"]
            # 清理并返回卡号
            return self._extract_card_number(content)
        except (KeyError, IndexError) as e:
            raise ValueError(f"API 返回格式异常，无法解析识别结果: {e}\n"
                             f"原始响应: {result}")


class OCRManager:
    """
    OCR 管理器。

    统一管理不同 OCR 引擎的创建和切换，为 UI 层提供简洁的调用接口。
    """

    ENGINE_MAP = {
        "本地测试模式": LocalTestEngine,
        "阿里云百炼 OCR": AliyunBailianOCR,
    }

    def __init__(self):
        """初始化 OCR 管理器，尝试从本地 config.ini 加载 API Key"""
        self._engines = {}
        self._current_engine_name = "本地测试模式"
        self._api_key = self._load_api_key_from_config()

    def _load_api_key_from_config(self) -> str:
        """从 config.ini 读取 API Key"""
        config_path = Path(__file__).parent / "config.ini"
        if not config_path.exists():
            return ""
        
        try:
            config = configparser.ConfigParser()
            config.read(str(config_path), encoding='utf-8')
            return config.get("ALIYUN", "API_KEY", fallback="").strip()
        except Exception:
            return ""

    def set_api_key(self, api_key: str):
        """
        设置 API Key（用于需要身份认证的引擎）。

        参数:
            api_key (str): API Key 字符串
        """
        self._api_key = api_key
        # 如果已创建阿里云引擎实例，更新其 key
        if "阿里云百炼 OCR" in self._engines:
            self._engines["阿里云百炼 OCR"].set_api_key(api_key)

    def set_engine(self, engine_name: str):
        """
        切换当前使用的 OCR 引擎。

        参数:
            engine_name (str): 引擎名称，必须是 ENGINE_MAP 中的键
        """
        if engine_name not in self.ENGINE_MAP:
            raise ValueError(f"不支持的 OCR 引擎: {engine_name}")
        self._current_engine_name = engine_name

    def _get_engine(self) -> OCREngine:
        """获取或创建当前引擎实例"""
        name = self._current_engine_name
        if name not in self._engines:
            engine_cls = self.ENGINE_MAP[name]
            if name == "阿里云百炼 OCR":
                self._engines[name] = engine_cls(api_key=self._api_key)
            else:
                self._engines[name] = engine_cls()
        return self._engines[name]

    def recognize(self, image: np.ndarray) -> str:
        """
        使用当前引擎识别银行卡号。

        参数:
            image (np.ndarray): 裁剪后的卡号区域图像

        返回:
            str: 识别出的银行卡号文本
        """
        engine = self._get_engine()
        return engine.recognize(image)

    @property
    def available_engines(self) -> list:
        """返回所有可用引擎名称的列表"""
        return list(self.ENGINE_MAP.keys())

    @property
    def current_engine_name(self) -> str:
        """返回当前引擎名称"""
        return self._current_engine_name
