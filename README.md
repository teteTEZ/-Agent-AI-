 项目结构说明


industrial_quality_inspection/
├── main.py                     主程序（上述完整代码）
├── models/                     模型目录
│   └── best.pt                YOLOv8 训练好的权重（可选）
├── reports/                    报告输出目录
├── test_images/               测试图像
└── requirements.txt           依赖文件


 依赖安装

bash
pip install ultralytics opencvpythonheadless numpy Pillow torch torchvision


 核心架构说明

| Agent | 职责 | 关键技术 |
||||
| 规划 Agent | 拆解质检流程、制定检测策略、图像预处理配置 | 策略库、ROI 规划、优先级调度 |
| 检测 Agent | 调用 YOLOv8 完成缺陷定位与分类 | YOLOv8、OpenCV 预处理、多 ROI 检测 |
| 校验 Agent | 长链推理对比标准、生成报告、标记可疑样本 | 规则引擎、置信度分析、可疑样本识别 |

 使用流程

1. 选择图像 → 上传工业零件图像
2. 配置参数 → 选择产品类型（精密零件/电子元件/金属铸件）、设置优先级
3. 开始质检 → 三 Agent 依次协作执行
4. 查看结果 → 左侧看日志与 Agent 状态，右侧看图像、缺陷列表、报告
5. 导出报告 → 生成 JSON 数据 + 文本报告

 扩展建议

 接入真实 YOLO 模型：将训练好的 best.pt 放入 models/ 目录，初始化时传入路径
 添加数据库：在 AgentOrchestrator 中加入 SQLite/PostgreSQL 存储历史记录
 API 服务：用 FastAPI 包装为 RESTful 接口，支持批量质检
 模型微调：使用你的工业缺陷数据集对 YOLOv8 进行迁移学习训练
