"""
工业质检 AI 助手 - 多 Agent 协作系统
基于 YOLOv8 + OpenCV 的工业零件缺陷检测
架构：规划 Agent + 检测 Agent + 校验 Agent
"""

import os
import sys
import json
import time
import logging
import threading
import queue
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any, Callable
from enum import Enum, auto
from pathlib import Path
from datetime import datetime
import hashlib
import base64
from io import BytesIO

# 图像处理
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 深度学习
import torch
import torch.nn as nn
from ultralytics import YOLO

# UI
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from tkinter.font import Font

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler('quality_inspection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ==================== 数据模型 ====================

class DefectType(Enum):
    """缺陷类型枚举"""
    SCRATCH = "划痕"
    DENT = "凹陷"
    CRACK = "裂纹"
    CONTAMINATION = "污染"
    DIMENSION_ERROR = "尺寸误差"
    COLOR_DEFECT = "色差"
    MISSING_PART = "缺件"
    DEFORMATION = "变形"
    UNKNOWN = "未知缺陷"

class InspectionStatus(Enum):
    """检测状态"""
    PENDING = "待检测"
    PLANNING = "规划阶段"
    DETECTING = "检测阶段"
    VERIFYING = "校验阶段"
    PASSED = "通过"
    FAILED = "不通过"
    SUSPICIOUS = "可疑"
    ERROR = "错误"

@dataclass
class Defect:
    """缺陷检测结果"""
    defect_type: DefectType
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    severity: str  # "轻微", "中等", "严重"
    description: str = ""
    image_crop: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        return {
            "defect_type": self.defect_type.value,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
            "severity": self.severity,
            "description": self.description
        }

@dataclass
class InspectionResult:
    """完整质检结果"""
    task_id: str
    image_path: str
    timestamp: str
    status: InspectionStatus
    defects: List[Defect] = field(default_factory=list)
    overall_score: float = 0.0
    report: str = ""
    processing_time: float = 0.0
    agent_logs: List[Dict] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "image_path": self.image_path,
            "timestamp": self.timestamp,
            "status": self.status.value,
            "defects": [d.to_dict() for d in self.defects],
            "overall_score": round(self.overall_score, 4),
            "report": self.report,
            "processing_time": round(self.processing_time, 2)
        }

@dataclass
class InspectionTask:
    """质检任务"""
    task_id: str
    image_path: str
    product_type: str
    priority: int = 1
    standards: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    
    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==================== 规划 Agent ====================

class PlanningAgent:
    """
    规划 Agent
    职责：拆解质检流程、制定检测策略、资源调度
    """
    
    def __init__(self):
        self.name = "规划Agent"
        self.strategies = self._load_strategies()
        logger.info("规划 Agent 初始化完成")
    
    def _load_strategies(self) -> Dict:
        """加载检测策略库"""
        return {
            "精密零件": {
                "required_checks": [
                    DefectType.SCRATCH, DefectType.DENT, DefectType.CRACK,
                    DefectType.DIMENSION_ERROR, DefectType.CONTAMINATION
                ],
                "confidence_threshold": 0.75,
                "severity_weights": {"轻微": 0.3, "中等": 0.6, "严重": 1.0},
                "roi_regions": [(0.1, 0.1, 0.9, 0.9)],  # 相对坐标
                "preprocessing": ["denoise", "contrast_enhance", "edge_sharpen"]
            },
            "电子元件": {
                "required_checks": [
                    DefectType.CONTAMINATION, DefectType.COLOR_DEFECT,
                    DefectType.MISSING_PART, DefectType.DEFORMATION
                ],
                "confidence_threshold": 0.8,
                "severity_weights": {"轻微": 0.2, "中等": 0.5, "严重": 1.0},
                "roi_regions": [(0.0, 0.0, 1.0, 1.0)],
                "preprocessing": ["white_balance", "denoise"]
            },
            "金属铸件": {
                "required_checks": [
                    DefectType.CRACK, DefectType.DENT, DefectType.SCRATCH,
                    DefectType.DEFORMATION
                ],
                "confidence_threshold": 0.7,
                "severity_weights": {"轻微": 0.4, "中等": 0.7, "严重": 1.0},
                "roi_regions": [(0.05, 0.05, 0.95, 0.95)],
                "preprocessing": ["histogram_equalization", "denoise"]
            }
        }
    
    def plan(self, task: InspectionTask) -> Dict:
        """
        制定检测计划
        返回完整的检测策略配置
        """
        log_entry = {
            "agent": self.name,
            "action": "plan",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3]
        }
        
        product_type = task.product_type
        if product_type not in self.strategies:
            product_type = "精密零件"  # 默认策略
        
        strategy = self.strategies[product_type].copy()
        strategy["task_id"] = task.task_id
        strategy["product_type"] = product_type
        
        # 根据优先级调整阈值
        if task.priority >= 3:
            strategy["confidence_threshold"] = max(0.85, strategy["confidence_threshold"])
        
        # 生成检测步骤
        steps = []
        for prep in strategy["preprocessing"]:
            steps.append({"type": "preprocess", "method": prep})
        steps.append({"type": "detect", "model": "yolov8", "classes": [d.value for d in strategy["required_checks"]]})
        steps.append({"type": "verify", "standards": task.standards})
        steps.append({"type": "report", "format": "detailed"})
        
        strategy["steps"] = steps
        
        log_entry["result"] = f"制定策略: {product_type}, 阈值: {strategy['confidence_threshold']}"
        logger.info(f"[{self.name}] {log_entry['result']}")
        
        return {
            "strategy": strategy,
            "log": log_entry
        }


# ==================== 检测 Agent ====================

class DetectionAgent:
    """
    检测 Agent
    职责：调用 YOLOv8 模型完成目标缺陷定位与分类
    """
    
    # 模拟缺陷颜色映射 (用于可视化)
    DEFECT_COLORS = {
        DefectType.SCRATCH: (0, 0, 255),      # 红色
        DefectType.DENT: (255, 0, 0),         # 蓝色
        DefectType.CRACK: (0, 255, 255),      # 黄色
        DefectType.CONTAMINATION: (255, 0, 255),  # 紫色
        DefectType.DIMENSION_ERROR: (0, 255, 0),  # 绿色
        DefectType.COLOR_DEFECT: (255, 255, 0),   # 青色
        DefectType.MISSING_PART: (128, 0, 128),   # 深紫
        DefectType.DEFORMATION: (255, 165, 0),    # 橙色
        DefectType.UNKNOWN: (128, 128, 128)       # 灰色
    }
    
    def __init__(self, model_path: Optional[str] = None):
        self.name = "检测Agent"
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.model_path = model_path
        self._init_model()
        logger.info(f"检测 Agent 初始化完成，设备: {self.device}")
    
    def _init_model(self):
        """初始化 YOLO 模型"""
        try:
            if self.model_path and os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
            else:
                # 使用预训练模型或创建模拟模型
                logger.warning("未找到指定模型，使用模拟检测模式")
                self.model = None
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self.model = None
    
    def preprocess(self, image: np.ndarray, methods: List[str]) -> np.ndarray:
        """
        图像预处理
        """
        processed = image.copy()
        
        for method in methods:
            if method == "denoise":
                processed = cv2.fastNlMeansDenoisingColored(processed, None, 10, 10, 7, 21)
            elif method == "contrast_enhance":
                lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                processed = cv2.merge([l, a, b])
                processed = cv2.cvtColor(processed, cv2.COLOR_LAB2BGR)
            elif method == "edge_sharpen":
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                processed = cv2.filter2D(processed, -1, kernel)
            elif method == "white_balance":
                result = cv2.xphoto.createSimpleWB().balanceWhite(processed) if hasattr(cv2, 'xphoto') else processed
                processed = result
            elif method == "histogram_equalization":
                if len(processed.shape) == 3:
                    ycrcb = cv2.cvtColor(processed, cv2.COLOR_BGR2YCrCb)
                    ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
                    processed = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        
        return processed
    
    def detect(self, image_path: str, strategy: Dict) -> Dict:
        """
        执行缺陷检测
        支持真实 YOLO 模型和模拟模式
        """
        log_entry = {
            "agent": self.name,
            "action": "detect",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3]
        }
        
        start_time = time.time()
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 预处理
        methods = strategy.get("preprocessing", [])
        if methods:
            image = self.preprocess(image, methods)
        
        # 获取 ROI
        h, w = image.shape[:2]
        roi_regions = strategy.get("roi_regions", [(0, 0, 1, 1)])
        
        all_defects = []
        annotated_image = image.copy()
        
        threshold = strategy.get("confidence_threshold", 0.5)
        
        if self.model is not None:
            # 真实 YOLO 检测
            results = self.model(image, conf=threshold, verbose=False)
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    # 映射到缺陷类型
                    defect_type = self._map_class_to_defect(cls)
                    severity = self._calculate_severity(conf, defect_type)
                    
                    defect = Defect(
                        defect_type=defect_type,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        severity=severity,
                        description=f"检测到{defect_type.value}，置信度{conf:.2%}",
                        image_crop=image[y1:y2, x1:x2]
                    )
                    all_defects.append(defect)
                    
                    # 绘制检测框
                    color = self.DEFECT_COLORS.get(defect_type, (128, 128, 128))
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                    label = f"{defect_type.value} {conf:.2f}"
                    cv2.putText(annotated_image, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            # 模拟检测模式（用于演示）
            all_defects = self._simulate_detection(image, strategy, annotated_image)
        
        processing_time = time.time() - start_time
        
        log_entry["result"] = f"检测到 {len(all_defects)} 个缺陷，耗时 {processing_time:.2f}s"
        logger.info(f"[{self.name}] {log_entry['result']}")
        
        return {
            "defects": all_defects,
            "annotated_image": annotated_image,
            "processing_time": processing_time,
            "log": log_entry,
            "preprocessed_image": image
        }
    
    def _map_class_to_defect(self, class_id: int) -> DefectType:
        """将模型类别映射到缺陷类型"""
        mapping = {
            0: DefectType.SCRATCH,
            1: DefectType.DENT,
            2: DefectType.CRACK,
            3: DefectType.CONTAMINATION,
            4: DefectType.DIMENSION_ERROR,
            5: DefectType.COLOR_DEFECT,
            6: DefectType.MISSING_PART,
            7: DefectType.DEFORMATION
        }
        return mapping.get(class_id, DefectType.UNKNOWN)
    
    def _calculate_severity(self, confidence: float, defect_type: DefectType) -> str:
        """计算缺陷严重程度"""
        if confidence >= 0.9:
            return "严重"
        elif confidence >= 0.75:
            return "中等"
        return "轻微"
    
    def _simulate_detection(self, image: np.ndarray, strategy: Dict, annotated: np.ndarray) -> List[Defect]:
        """
        模拟检测（用于无模型时的演示）
        基于图像特征生成模拟缺陷结果
        """
        defects = []
        h, w = image.shape[:2]
        
        # 模拟随机缺陷（实际项目中应使用真实模型）
        required = strategy.get("required_checks", [DefectType.SCRATCH])
        
        # 基于图像特征简单分析
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 边缘检测模拟划痕
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / (h * w)
        
        if edge_ratio > 0.05 and DefectType.SCRATCH in required:
            # 模拟划痕
            x1, y1 = int(w*0.2), int(h*0.3)
            x2, y2 = int(w*0.6), int(h*0.35)
            defects.append(Defect(
                defect_type=DefectType.SCRATCH,
                confidence=0.85,
                bbox=(x1, y1, x2, y2),
                severity="中等",
                description="表面发现线性划痕痕迹",
                image_crop=image[y1:y2, x1:x2]
            ))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), self.DEFECT_COLORS[DefectType.SCRATCH], 2)
            cv2.putText(annotated, "划痕 0.85", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.DEFECT_COLORS[DefectType.SCRATCH], 2)
        
        # 模拟凹陷（基于亮度变化）
        mean_brightness = np.mean(gray)
        if mean_brightness < 100 and DefectType.DENT in required:
            x1, y1 = int(w*0.5), int(h*0.5)
            x2, y2 = int(w*0.7), int(h*0.7)
            defects.append(Defect(
                defect_type=DefectType.DENT,
                confidence=0.78,
                bbox=(x1, y1, x2, y2),
                severity="中等",
                description="局部区域亮度异常，疑似凹陷",
                image_crop=image[y1:y2, x1:x2]
            ))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), self.DEFECT_COLORS[DefectType.DENT], 2)
            cv2.putText(annotated, "凹陷 0.78", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.DEFECT_COLORS[DefectType.DENT], 2)
        
        # 模拟污染
        std = np.std(gray)
        if std < 30 and DefectType.CONTAMINATION in required:
            x1, y1 = int(w*0.1), int(h*0.1)
            x2, y2 = int(w*0.3), int(h*0.3)
            defects.append(Defect(
                defect_type=DefectType.CONTAMINATION,
                confidence=0.72,
                bbox=(x1, y1, x2, y2),
                severity="轻微",
                description="区域纹理异常，可能存在污染",
                image_crop=image[y1:y2, x1:x2]
            ))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), self.DEFECT_COLORS[DefectType.CONTAMINATION], 2)
            cv2.putText(annotated, "污染 0.72", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.DEFECT_COLORS[DefectType.CONTAMINATION], 2)
        
        return defects


# ==================== 校验 Agent ====================

class VerificationAgent:
    """
    校验 Agent
    职责：长链推理对比质检标准，生成缺陷报告，标记可疑样本
    """
    
    def __init__(self):
        self.name = "校验Agent"
        self.standards_db = self._load_standards()
        logger.info("校验 Agent 初始化完成")
    
    def _load_standards(self) -> Dict:
        """加载质检标准库"""
        return {
            "精密零件": {
                "max_defects": 3,
                "max_severity": "中等",
                "critical_defects": [DefectType.CRACK.value, DefectType.DIMENSION_ERROR.value],
                "score_threshold": 85,
                "dimensions": {"length": (99.5, 100.5), "width": (49.5, 50.5)}
            },
            "电子元件": {
                "max_defects": 2,
                "max_severity": "轻微",
                "critical_defects": [DefectType.MISSING_PART.value, DefectType.CONTAMINATION.value],
                "score_threshold": 90,
                "dimensions": {}
            },
            "金属铸件": {
                "max_defects": 5,
                "max_severity": "严重",
                "critical_defects": [DefectType.CRACK.value],
                "score_threshold": 75,
                "dimensions": {}
            }
        }
    
    def verify(self, task: InspectionTask, detection_result: Dict, strategy: Dict) -> Dict:
        """
        执行校验与推理
        长链推理过程：
        1. 缺陷分类与严重度评估
        2. 与标准对比
        3. 综合评分计算
        4. 可疑样本标记
        5. 生成详细报告
        """
        log_entry = {
            "agent": self.name,
            "action": "verify",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3]
        }
        
        defects = detection_result["defects"]
        product_type = strategy.get("product_type", "精密零件")
        standards = self.standards_db.get(product_type, self.standards_db["精密零件"])
        
        # 1. 缺陷分析
        analysis = self._analyze_defects(defects, standards)
        
        # 2. 长链推理 - 逐步评估
        reasoning_chain = self._chain_reasoning(defects, analysis, standards)
        
        # 3. 综合评分
        overall_score = self._calculate_score(defects, analysis, standards, strategy)
        
        # 4. 判定状态
        status = self._determine_status(overall_score, analysis, standards)
        
        # 5. 标记可疑样本
        suspicious = self._mark_suspicious(defects, analysis)
        
        # 6. 生成报告
        report = self._generate_report(task, defects, analysis, reasoning_chain, 
                                      overall_score, status, suspicious)
        
        log_entry["result"] = f"校验完成，评分: {overall_score:.1f}，状态: {status.value}"
        logger.info(f"[{self.name}] {log_entry['result']}")
        
        return {
            "defects": defects,
            "analysis": analysis,
            "reasoning_chain": reasoning_chain,
            "overall_score": overall_score,
            "status": status,
            "suspicious_items": suspicious,
            "report": report,
            "log": log_entry
        }
    
    def _analyze_defects(self, defects: List[Defect], standards: Dict) -> Dict:
        """缺陷统计分析"""
        type_count = {}
        severity_count = {"轻微": 0, "中等": 0, "严重": 0}
        critical_found = []
        
        for d in defects:
            type_name = d.defect_type.value
            type_count[type_name] = type_count.get(type_name, 0) + 1
            severity_count[d.severity] = severity_count.get(d.severity, 0) + 1
            
            if type_name in standards.get("critical_defects", []):
                critical_found.append(d)
        
        return {
            "total_defects": len(defects),
            "type_distribution": type_count,
            "severity_distribution": severity_count,
            "critical_defects": critical_found,
            "has_critical": len(critical_found) > 0,
            "max_severity_found": self._get_max_severity(severity_count)
        }
    
    def _get_max_severity(self, severity_count: Dict) -> str:
        """获取最高严重级别"""
        if severity_count.get("严重", 0) > 0:
            return "严重"
        elif severity_count.get("中等", 0) > 0:
            return "中等"
        return "轻微"
    
    def _chain_reasoning(self, defects: List[Defect], analysis: Dict, standards: Dict) -> List[str]:
        """
        长链推理过程
        模拟多步逻辑推理
        """
        chain = []
        
        # 步骤1：基础统计
        chain.append(f"步骤1 - 缺陷统计：共发现 {analysis['total_defects']} 处缺陷")
        for dtype, count in analysis["type_distribution"].items():
            chain.append(f"  └─ {dtype}: {count} 处")
        
        # 步骤2：严重度评估
        chain.append(f"步骤2 - 严重度评估：最高级别为「{analysis['max_severity_found']}」")
        if analysis["has_critical"]:
            critical_names = [d.defect_type.value for d in analysis["critical_defects"]]
            chain.append(f"  ⚠️ 发现关键缺陷: {', '.join(critical_names)}")
        
        # 步骤3：标准对比
        max_allowed = standards.get("max_defects", 3)
        chain.append(f"步骤3 - 标准对比：允许最大缺陷数 {max_allowed}，实际 {analysis['total_defects']}")
        if analysis["total_defects"] > max_allowed:
            chain.append(f"  ❌ 缺陷数量超标: {analysis['total_defects']} > {max_allowed}")
        else:
            chain.append(f"  ✅ 缺陷数量合格")
        
        # 步骤4：关键缺陷检查
        if analysis["has_critical"]:
            chain.append(f"步骤4 - 关键缺陷检查：存在不可接受的关键缺陷，直接判定不合格")
        else:
            chain.append(f"步骤4 - 关键缺陷检查：未发现关键缺陷，继续评估")
        
        # 步骤5：综合判定
        chain.append(f"步骤5 - 综合判定：基于缺陷数量、严重度、关键缺陷进行最终评分")
        
        return chain
    
    def _calculate_score(self, defects: List[Defect], analysis: Dict, 
                        standards: Dict, strategy: Dict) -> float:
        """计算综合评分"""
        base_score = 100.0
        
        # 缺陷数量扣分
        max_defects = standards.get("max_defects", 3)
        if analysis["total_defects"] > max_defects:
            base_score -= (analysis["total_defects"] - max_defects) * 15
        
        # 严重度扣分
        weights = strategy.get("severity_weights", {"轻微": 0.3, "中等": 0.6, "严重": 1.0})
        for d in defects:
            weight = weights.get(d.severity, 0.5)
            base_score -= weight * 10
        
        # 关键缺陷额外扣分
        if analysis["has_critical"]:
            base_score -= 30
        
        # 置信度修正
        for d in defects:
            if d.confidence < 0.8:
                base_score += 2  # 低置信度可能误检，适当补偿
        
        return max(0, min(100, base_score))
    
    def _determine_status(self, score: float, analysis: Dict, standards: Dict) -> InspectionStatus:
        """判定最终状态"""
        threshold = standards.get("score_threshold", 85)
        
        if analysis["has_critical"]:
            return InspectionStatus.FAILED
        
        if score >= threshold and analysis["total_defects"] <= standards.get("max_defects", 3):
            return InspectionStatus.PASSED
        elif score >= threshold * 0.7:
            return InspectionStatus.SUSPICIOUS
        
        return InspectionStatus.FAILED
    
    def _mark_suspicious(self, defects: List[Defect], analysis: Dict) -> List[Dict]:
        """标记可疑样本"""
        suspicious = []
        
        for i, d in enumerate(defects):
            reasons = []
            
            # 低置信度可疑
            if d.confidence < 0.75:
                reasons.append("置信度偏低，可能误检")
            
            # 边界缺陷可疑
            if d.severity == "中等" and d.confidence < 0.8:
                reasons.append("严重度判定边界模糊")
            
            # 小尺寸可疑
            x1, y1, x2, y2 = d.bbox
            area = (x2-x1) * (y2-y1)
            if area < 100:  # 小于100像素
                reasons.append("缺陷区域过小，疑似噪声")
            
            if reasons:
                suspicious.append({
                    "index": i,
                    "defect": d,
                    "reasons": reasons,
                    "recommendation": "建议人工复核"
                })
        
        return suspicious
    
    def _generate_report(self, task: InspectionTask, defects: List[Defect], 
                        analysis: Dict, reasoning: List[str], score: float,
                        status: InspectionStatus, suspicious: List[Dict]) -> str:
        """生成详细质检报告"""
        lines = []
        lines.append("=" * 60)
        lines.append("           工业质检 AI 助手 - 检测报告")
        lines.append("=" * 60)
        lines.append(f"任务编号: {task.task_id}")
        lines.append(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"产品类型: {task.product_type}")
        lines.append(f"图像路径: {task.image_path}")
        lines.append("-" * 60)
        
        lines.append("\n【一、检测摘要】")
        lines.append(f"  综合评分: {score:.1f}/100")
        lines.append(f"  判定结果: {status.value}")
        lines.append(f"  缺陷总数: {analysis['total_defects']}")
        lines.append(f"  可疑样本: {len(suspicious)}")
        
        lines.append("\n【二、推理过程】")
        for step in reasoning:
            lines.append(f"  {step}")
        
        lines.append("\n【三、缺陷详情】")
        if not defects:
            lines.append("  ✓ 未发现缺陷")
        else:
            for i, d in enumerate(defects, 1):
                lines.append(f"\n  缺陷 #{i}")
                lines.append(f"    类型: {d.defect_type.value}")
                lines.append(f"    置信度: {d.confidence:.2%}")
                lines.append(f"    严重度: {d.severity}")
                lines.append(f"    位置: ({d.bbox[0]}, {d.bbox[1]}) - ({d.bbox[2]}, {d.bbox[3]})")
                lines.append(f"    描述: {d.description}")
        
        if suspicious:
            lines.append("\n【四、可疑样本标记】")
            for s in suspicious:
                lines.append(f"\n  缺陷 #{s['index']+1}")
                for reason in s["reasons"]:
                    lines.append(f"    ⚠️ {reason}")
                lines.append(f"    建议: {s['recommendation']}")
        
        lines.append("\n【五、结论与建议】")
        if status == InspectionStatus.PASSED:
            lines.append("  ✅ 产品通过质检，可以进入下一工序")
        elif status == InspectionStatus.SUSPICIOUS:
            lines.append("  ⚠️ 产品存在可疑项，建议进行人工复核")
            lines.append("  重点关注：可疑样本中的低置信度检测结果")
        else:
            lines.append("  ❌ 产品未通过质检，建议返工或报废")
            if analysis["has_critical"]:
                lines.append("  关键缺陷不可修复，建议直接报废处理")
        
        lines.append("\n" + "=" * 60)
        lines.append("报告生成完毕 | 多Agent协作质检系统")
        lines.append("=" * 60)
        
        return "\n".join(lines)


# ==================== 协作调度器 ====================

class AgentOrchestrator:
    """
    多 Agent 协作调度器
    负责任务分发、状态管理、结果聚合
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.planning_agent = PlanningAgent()
        self.detection_agent = DetectionAgent(model_path)
        self.verification_agent = VerificationAgent()
        
        self.task_queue = queue.Queue()
        self.result_callback: Optional[Callable] = None
        self.is_running = False
        self.worker_thread: Optional[threading.Thread] = None
        
        self.history: List[InspectionResult] = []
        self.current_task: Optional[InspectionTask] = None
        
        logger.info("协作调度器初始化完成")
    
    def set_result_callback(self, callback: Callable):
        """设置结果回调函数"""
        self.result_callback = callback
    
    def submit_task(self, task: InspectionTask) -> str:
        """提交质检任务"""
        self.task_queue.put(task)
        logger.info(f"任务 {task.task_id} 已提交")
        return task.task_id
    
    def process_single(self, task: InspectionTask) -> InspectionResult:
        """处理单个任务（同步）"""
        start_time = time.time()
        agent_logs = []
        
        try:
            # 阶段1: 规划
            plan_result = self.planning_agent.plan(task)
            agent_logs.append(plan_result["log"])
            
            # 阶段2: 检测
            detect_result = self.detection_agent.detect(task.image_path, plan_result["strategy"])
            agent_logs.append(detect_result["log"])
            
            # 阶段3: 校验
            verify_result = self.verification_agent.verify(
                task, detect_result, plan_result["strategy"]
            )
            agent_logs.append(verify_result["log"])
            
            # 组装结果
            total_time = time.time() - start_time
            
            result = InspectionResult(
                task_id=task.task_id,
                image_path=task.image_path,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status=verify_result["status"],
                defects=verify_result["defects"],
                overall_score=verify_result["overall_score"],
                report=verify_result["report"],
                processing_time=total_time,
                agent_logs=agent_logs
            )
            
            self.history.append(result)
            return result
            
        except Exception as e:
            logger.error(f"任务处理失败: {e}")
            return InspectionResult(
                task_id=task.task_id,
                image_path=task.image_path,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status=InspectionStatus.ERROR,
                report=f"处理错误: {str(e)}",
                processing_time=time.time() - start_time
            )
    
    def start_worker(self):
        """启动后台工作线程"""
        if self.is_running:
            return
        
        self.is_running = True
        
        def worker_loop():
            while self.is_running:
                try:
                    task = self.task_queue.get(timeout=1)
                    result = self.process_single(task)
                    
                    if self.result_callback:
                        self.result_callback(result)
                        
                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"工作线程错误: {e}")
        
        self.worker_thread = threading.Thread(target=worker_loop, daemon=True)
        self.worker_thread.start()
        logger.info("后台工作线程已启动")
    
    def stop_worker(self):
        """停止后台工作线程"""
        self.is_running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=2)
        logger.info("后台工作线程已停止")
    
    def export_report(self, result: InspectionResult, output_dir: str = "./reports"):
        """导出检测报告"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 导出 JSON
        json_path = os.path.join(output_dir, f"{result.task_id}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        
        # 导出文本报告
        txt_path = os.path.join(output_dir, f"{result.task_id}_report.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(result.report)
        
        logger.info(f"报告已导出: {json_path}, {txt_path}")
        return json_path, txt_path


# ==================== 可视化界面 ====================

class InspectionUI:
    """
    Tkinter 可视化界面
    支持图像上传、实时检测、结果展示、报告导出
    """
    
    def __init__(self, orchestrator: AgentOrchestrator):
        self.orchestrator = orchestrator
        self.root = tk.Tk()
        self.root.title("工业质检 AI 助手 - 多Agent协作系统")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        self.current_image: Optional[np.ndarray] = None
        self.current_result: Optional[InspectionResult] = None
        self.annotated_image: Optional[np.ndarray] = None
        
        self._setup_styles()
        self._build_ui()
        
        # 设置回调
        self.orchestrator.set_result_callback(self._on_result_ready)
    
    def _setup_styles(self):
        """配置样式"""
        self.style = ttk.Style()
        self.style.configure('Header.TLabel', font=('Microsoft YaHei', 16, 'bold'))
        self.style.configure('SubHeader.TLabel', font=('Microsoft YaHei', 12, 'bold'))
        self.style.configure('Agent.TLabelframe', font=('Microsoft YaHei', 10, 'bold'))
        self.style.configure('Action.TButton', font=('Microsoft YaHei', 11))
        
        # 状态颜色
        self.status_colors = {
            InspectionStatus.PASSED: '#28a745',
            InspectionStatus.FAILED: '#dc3545',
            InspectionStatus.SUSPICIOUS: '#ffc107',
            InspectionStatus.PENDING: '#6c757d',
            InspectionStatus.DETECTING: '#17a2b8'
        }
    
    def _build_ui(self):
        """构建界面"""
        # 主容器
        main_container = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧面板
        left_frame = ttk.Frame(main_container, width=400)
        main_container.add(left_frame, weight=1)
        
        # 右侧面板
        right_frame = ttk.Frame(main_container)
        main_container.add(right_frame, weight=3)
        
        self._build_left_panel(left_frame)
        self._build_right_panel(right_frame)
    
    def _build_left_panel(self, parent):
        """构建左侧面板 - 控制与日志"""
        # 标题
        ttk.Label(parent, text="🔧 控制面板", style='Header.TLabel').pack(pady=(0, 10))
        
        # 文件选择区域
        file_frame = ttk.LabelFrame(parent, text="图像选择", padding=10)
        file_frame.pack(fill=tk.X, pady=5)
        
        self.file_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.file_path_var, state='readonly').pack(fill=tk.X)
        ttk.Button(file_frame, text="选择图像", command=self._select_image).pack(pady=5)
        
        # 产品类型选择
        type_frame = ttk.LabelFrame(parent, text="产品配置", padding=10)
        type_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(type_frame, text="产品类型:").pack(anchor=tk.W)
        self.product_type = ttk.Combobox(type_frame, values=["精密零件", "电子元件", "金属铸件"])
        self.product_type.set("精密零件")
        self.product_type.pack(fill=tk.X, pady=2)
        
        ttk.Label(type_frame, text="优先级:").pack(anchor=tk.W)
        self.priority = ttk.Spinbox(type_frame, from_=1, to=5, width=10)
        self.priority.set(1)
        self.priority.pack(anchor=tk.W, pady=2)
        
        # 操作按钮
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, pady=10)
        
        self.start_btn = ttk.Button(btn_frame, text="🚀 开始质检", command=self._start_inspection)
        self.start_btn.pack(fill=tk.X, pady=2)
        
        self.export_btn = ttk.Button(btn_frame, text="📄 导出报告", command=self._export_report)
        self.export_btn.pack(fill=tk.X, pady=2)
        
        # Agent 状态显示
        agent_frame = ttk.LabelFrame(parent, text="Agent 协作状态", padding=10)
        agent_frame.pack(fill=tk.X, pady=5)
        
        self.agent_status = {}
        for agent_name in ["规划Agent", "检测Agent", "校验Agent"]:
            frame = ttk.Frame(agent_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"● {agent_name}", font=('Microsoft YaHei', 10)).pack(side=tk.LEFT)
            status_label = ttk.Label(frame, text="待机", foreground='gray')
            status_label.pack(side=tk.RIGHT)
            self.agent_status[agent_name] = status_label
        
        # 日志区域
        log_frame = ttk.LabelFrame(parent, text="系统日志", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.log_text = scrolledtext.ScrolledText(
            log_frame, height=15, wrap=tk.WORD, font=('Consolas', 9)
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
    
    def _build_right_panel(self, parent):
        """构建右侧面板 - 图像与结果"""
        # 标题
        ttk.Label(parent, text="📊 质检工作台", style='Header.TLabel').pack(pady=(0, 10))
        
        # 图像显示区域
        img_frame = ttk.LabelFrame(parent, text="检测图像", padding=5)
        img_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.canvas = tk.Canvas(img_frame, bg='#2d2d2d', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 绑定滚轮缩放
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.scale = 1.0
        
        # 结果显示区域
        result_frame = ttk.LabelFrame(parent, text="检测结果", padding=10)
        result_frame.pack(fill=tk.X, pady=5)
        
        # 状态显示
        status_row = ttk.Frame(result_frame)
        status_row.pack(fill=tk.X, pady=2)
        
        ttk.Label(status_row, text="质检状态:", font=('Microsoft YaHei', 11, 'bold')).pack(side=tk.LEFT)
        self.status_label = ttk.Label(status_row, text="待检测", font=('Microsoft YaHei', 11))
        self.status_label.pack(side=tk.LEFT, padx=5)
        
        # 评分显示
        score_row = ttk.Frame(result_frame)
        score_row.pack(fill=tk.X, pady=2)
        
        ttk.Label(score_row, text="综合评分:", font=('Microsoft YaHei', 11)).pack(side=tk.LEFT)
        self.score_label = ttk.Label(score_row, text="--", font=('Microsoft YaHei', 14, 'bold'))
        self.score_label.pack(side=tk.LEFT, padx=5)
        
        # 缺陷列表
        defect_frame = ttk.Frame(result_frame)
        defect_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(defect_frame, text="缺陷列表:", font=('Microsoft YaHei', 11)).pack(anchor=tk.W)
        
        # Treeview 显示缺陷
        columns = ('type', 'confidence', 'severity', 'position')
        self.defect_tree = ttk.Treeview(defect_frame, columns=columns, show='headings', height=4)
        self.defect_tree.heading('type', text='类型')
        self.defect_tree.heading('confidence', text='置信度')
        self.defect_tree.heading('severity', text='严重度')
        self.defect_tree.heading('position', text='位置')
        
        self.defect_tree.column('type', width=100)
        self.defect_tree.column('confidence', width=80)
        self.defect_tree.column('severity', width=80)
        self.defect_tree.column('position', width=150)
        
        self.defect_tree.pack(fill=tk.X)
        
        # 报告预览
        report_frame = ttk.LabelFrame(parent, text="报告预览", padding=5)
        report_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.report_text = scrolledtext.ScrolledText(
            report_frame, height=10, wrap=tk.WORD, font=('Microsoft YaHei', 9)
        )
        self.report_text.pack(fill=tk.BOTH, expand=True)
    
    def _select_image(self):
        """选择图像文件"""
        file_path = filedialog.askopenfilename(
            title="选择质检图像",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self.file_path_var.set(file_path)
            self._load_image(file_path)
            self._log(f"已选择图像: {file_path}")
    
    def _load_image(self, path: str):
        """加载并显示图像"""
        self.current_image = cv2.imread(path)
        if self.current_image is not None:
            self._display_image(self.current_image)
    
    def _display_image(self, image: np.ndarray):
        """在画布上显示图像"""
        # 转换颜色空间
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 获取画布尺寸
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w < 10:
            canvas_w = 800
            canvas_h = 600
        
        # 缩放适应
        h, w = rgb_image.shape[:2]
        scale_w = canvas_w / w
        scale_h = canvas_h / h
        self.scale = min(scale_w, scale_h, 1.0)
        
        new_w = int(w * self.scale)
        new_h = int(h * self.scale)
        
        resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # 转换为 PIL 并显示
        pil_image = Image.fromarray(resized)
        self.photo = ImageTk.PhotoImage(pil_image)
        
        self.canvas.delete("all")
        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
    
    def _on_mousewheel(self, event):
        """鼠标滚轮缩放"""
        if event.delta > 0:
            self.scale *= 1.1
        else:
            self.scale *= 0.9
        
        if self.current_image is not None:
            self._display_image(self.current_image)
    
    def _start_inspection(self):
        """开始质检流程"""
        image_path = self.file_path_var.get()
        if not image_path or not os.path.exists(image_path):
            messagebox.showwarning("警告", "请先选择有效的图像文件")
            return
        
        # 生成任务ID
        task_id = f"INS-{datetime.now().strftime('%Y%m%d%H%M%S')}-{hashlib.md5(image_path.encode()).hexdigest()[:6]}"
        
        task = InspectionTask(
            task_id=task_id,
            image_path=image_path,
            product_type=self.product_type.get(),
            priority=int(self.priority.get())
        )
        
        self._log(f"开始质检任务: {task_id}")
        self._update_agent_status("规划Agent", "运行中", "blue")
        
        # 在后台线程执行
        threading.Thread(target=self._run_inspection, args=(task,), daemon=True).start()
    
    def _run_inspection(self, task: InspectionTask):
        """运行质检（后台线程）"""
        self.start_btn.configure(state='disabled')
        
        try:
            result = self.orchestrator.process_single(task)
            self.root.after(0, self._update_ui_with_result, result)
        except Exception as e:
            self.root.after(0, lambda: self._log(f"错误: {str(e)}"))
        finally:
            self.root.after(0, lambda: self.start_btn.configure(state='normal'))
    
    def _on_result_ready(self, result: InspectionResult):
        """结果回调（后台线程调用）"""
        self.root.after(0, self._update_ui_with_result, result)
    
    def _update_ui_with_result(self, result: InspectionResult):
        """更新UI显示结果"""
        self.current_result = result
        
        # 更新状态
        color = self.status_colors.get(result.status, 'gray')
        self.status_label.configure(text=result.status.value, foreground=color)
        
        # 更新评分
        self.score_label.configure(text=f"{result.overall_score:.1f}")
        if result.overall_score >= 85:
            self.score_label.configure(foreground='green')
        elif result.overall_score >= 60:
            self.score_label.configure(foreground='orange')
        else:
            self.score_label.configure(foreground='red')
        
        # 更新缺陷列表
        for item in self.defect_tree.get_children():
            self.defect_tree.delete(item)
        
        for defect in result.defects:
            pos = f"({defect.bbox[0]},{defect.bbox[1]})-({defect.bbox[2]},{defect.bbox[3]})"
            self.defect_tree.insert('', tk.END, values=(
                defect.defect_type.value,
                f"{defect.confidence:.2%}",
                defect.severity,
                pos
            ))
        
        # 更新报告
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, result.report)
        
        # 更新Agent状态
        for log in result.agent_logs:
            self._update_agent_status(log["agent"], "完成", "green")
        
        # 显示标注图像
        if hasattr(result, '_annotated') and result._annotated is not None:
            self._display_image(result._annotated)
        
        self._log(f"任务完成: {result.task_id}, 状态: {result.status.value}, 耗时: {result.processing_time:.2f}s")
    
    def _update_agent_status(self, agent_name: str, status: str, color: str):
        """更新Agent状态显示"""
        if agent_name in self.agent_status:
            self.agent_status[agent_name].configure(text=status, foreground=color)
    
    def _export_report(self):
        """导出报告"""
        if not self.current_result:
            messagebox.showwarning("警告", "暂无检测结果可导出")
            return
        
        output_dir = filedialog.askdirectory(title="选择导出目录")
        if output_dir:
            paths = self.orchestrator.export_report(self.current_result, output_dir)
            messagebox.showinfo("成功", f"报告已导出:\n{paths[0]}\n{paths[1]}")
            self._log(f"报告已导出到: {output_dir}")
    
    def _log(self, message: str):
        """添加日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
    
    def run(self):
        """运行界面"""
        self._log("系统启动 - 多Agent协作工业质检AI助手")
        self._log("等待图像输入...")
        self.root.mainloop()


# ==================== 主程序入口 ====================

def main():
    """主入口"""
    print("=" * 60)
    print("  工业质检 AI 助手 - 多Agent协作系统")
    print("  架构: 规划Agent + 检测Agent + 校验Agent")
    print("=" * 60)
    
    # 检查依赖
    try:
        import ultralytics
        print(f"✓ YOLO (ultralytics) 版本: {ultralytics.__version__}")
    except ImportError:
        print("✗ 未安装 ultralytics，将使用模拟检测模式")
        print("  安装命令: pip install ultralytics")
    
    try:
        import cv2
        print(f"✓ OpenCV 版本: {cv2.__version__}")
    except ImportError:
        print("✗ 未安装 OpenCV")
        return
    
    # 初始化调度器
    # 如果有训练好的模型，传入路径: model_path="path/to/best.pt"
    orchestrator = AgentOrchestrator(model_path=None)
    
    # 启动UI
    app = InspectionUI(orchestrator)
    app.run()


if __name__ == "__main__":
    # 导入 ImageTk
    try:
        from PIL import ImageTk
    except ImportError:
        print("请安装 Pillow: pip install Pillow")
        sys.exit(1)
    
    main()
