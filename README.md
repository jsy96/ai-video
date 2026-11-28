# 合成视频多维评测工具（ai-video-eval）

忠实复刻《18个场景硬核对比评测：谁是国产AI视频模型一哥？》这类人工评测的**逻辑认知体系**，把它自动化为一个可独立手搓、零训练、免费运行的 Web 应用：对合成类视频做多维度打分、封闭清单检查、加权聚合，输出原文那种 `A(88.2)>B(85.1)=C(84.5)>D(70.0)` 形态的排名。

## 更新记录

- **2026-11-28　v1.0.261128-2**　新增 `start.bat` 一键启动脚本（双击或 cmd 运行，内部全英文防 GBK 乱码；`cd /d "%~dp0"` 兼容任意工作目录，失败时 `pause` 不闪退）。
- **2026-11-28　v1.0.261128-1**　初始实现：四维正交架构（业务皮/锚点簇/提示词激活/合成-ee）+ 8 个零训练 CV 维度 + 19 个场景库 + 全局锚点簇库（10 簇）+ 可选 VLM 判官 + 加权 Borda 排名；端到端实测通过（测试视频 A>B 排名验证）。

## 核心设计：四维正交架构

人工评测文里"真实生活/电商/经典电影/动画/广告"五大（实为七类）场景是**业务外皮**，真正被测的是一簇与业务域正交的**通用世界知识**（流体、刚体、材质光学……）。本系统把评测单元拆成四元组：

| 维度 | 是什么 | 在系统里 |
|---|---|---|
| 业务域标签 | 为什么评（商用/复刻/投放），只影响**权重偏好**与**结论措辞** | `clusters.yaml` 的 `business` 段 |
| 锚点簇库 | 评什么——全局组织的封闭知识（10 簇 × 2-3 条检查 ≈ 25 条原子判定），与业务正交 | `clusters.yaml` 的 `clusters` 段 |
| 提示词 | 怎么触达——实体词典命中激活簇（零训练纯查表），场景可用 `clusters_override` 显式指定 | `clusters.py` |
| 合成-ee 身份 | 相对于谁评——"像不像"永远是相对一个具体锚点（实拍视频/原版电影/产品图） | `scenarios.yaml` 每场景的 `anchor_hint` + 上传锚点视频 |

同一簇（如流体）出现在油泼面（生活/电商）、溪水口红（电商/广告）、雨中曲（电影）——业务皮换皮不换肌肉；评测系统外置的"智能"全部来自这张封闭清单，故其复杂度远小于被评测的 Sora 类模型（被评测模型的知识是 10⁹ 级参数隐式编码，本系统是几十条 YAML 显式判定）。

## 评分流水线

1. **自动 CV 指标（零训练、纯 CPU、确定性）** —— `metrics.py`
   - `subject_consistency` / `background_consistency`：隔帧 SSIM（中心区域 / 四边条带）
   - `motion_smoothness` / `dynamic_degree`：Farnebäck 稠密光流的 jerk 与均值
   - `temporal_flicker`：低分辨率亮度帧差方差
   - `imaging_quality`：Laplacian 方差（清晰度）
   - `colorfulness`：Hasler & Süsstrunk 色彩度
   - `anchor_fidelity`：与合成-ee 锚点视频按时间对齐的 SSIM（未上传锚点则跳过、权重摊派）
2. **封闭检查清单（人工点选或可选 VLM）** —— 按**激活的锚点簇分组**展示；bool→100/0，score(1-5)→×20
3. **加权聚合** —— 权重解析顺序：默认权重 ← 业务域偏好 ← 场景显式覆盖；`total = (1-check_weight)×auto + check_weight×checks`
4. **排名** —— 分差 <3 分判并列，复刻原文 `A>B=C>D` 输出；按业务皮给结论档（完全可以用 / 可用建议剪辑 / 仅作灵感参考）

## 文件结构

```
ai-video/
├── app.py               # FastAPI 入口（版本号常量 APP_VERSION 在此）
├── metrics.py           # 传统 CV 维度打分（零训练；归一化常数集中于 DIM_NORM）
├── clusters.py          # 提示词→实体命中→锚点簇激活（零训练查表）
├── vlm_judge.py         # 可选 VLM 判官（OpenAI 兼容接口，默认 dashscope qwen-vl）
├── data/
│   ├── clusters.yaml    # 全局锚点簇库（10 簇）+ 业务域权重偏好
│   └── scenarios.yaml   # 场景库（19 场景：提示词与对照物均摘自评测原文）
├── static/index.html    # 前端（四维信息面板/维度表/雷达图/簇分组清单/排名）
├── scripts/make_test_video.py  # 生成合成测试视频用于端到端验证
├── videos/              # 上传视频落盘（gitignore）
├── pyproject.toml
├── start.bat            # 一键启动脚本（双击即可运行）
└── README.md
```

## 运行

本机用 uv 管理 Python（3.12）：

```bash
cd ai-video
uv run app.py          # 依赖自动同步；打开 http://127.0.0.1:8000
```

或直接双击项目根目录的 `start.bat`（无需手敲命令）。

端到端自测（可选）：

```bash
uv run scripts/make_test_video.py <临时目录>   # 生成 A_smooth.mp4 / B_flicker.mp4
```

然后在页面里选任一场景，两行分别填模型名 A/B 并上传两段视频 → 开始评测 → 生成排名，应得到 `A>B`。

### 可选启用 VLM 判官（不配则纯人工，完全免费）

```bash
set VLM_API_KEY=你的key
set VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1   # 默认值
set VLM_MODEL=qwen-vl-max
```

启用后清单区出现"VLM 自动打分"按钮：采样 8 帧 + 封闭清单注入 prompt + JSON 强制输出（温度 0）。需要在环境中补 `openai` 包：`uv add openai` 或 `uv run --with openai app.py`。

## 与评测原文逻辑的对应关系

| 原文的人工行为 | 本系统的实现 |
|---|---|
| "勺子变异/辣椒膨胀/水球化"逐项挑错 | 锚点簇实例化的封闭清单，人工点选或 VLM 打分 |
| "人物稳定性/产品细节一致" | 中心区域隔帧 SSIM → `subject_consistency` |
| "脚步水花无懈可击的流畅度" | 光流 jerk → `motion_smoothness` |
| 去面馆实拍做对照 / 原版电影做对照 | 锚点视频上传 → `anchor_fidelity`（合成-ee 显式化） |
| "五轮抽卡选最具代表性的一个" | 同一模型多次上传；排名按中位数/择优（当前按条目参与排名） |
| "A>B=C>D" 排名 | 分差 <3 判并列的加权聚合 |
| "欢迎专业人士指正" | 清单/权重全在 YAML，人工可直接修订（κ 校准可后续扩展） |

## 必须诚实标注的边界

1. **归一化常数是手工标定的代理值**（`metrics.py` 的 `DIM_NORM`：如清晰度 ÷1200、光流 ×8 饱和点），跨分辨率/码率会漂移——排名用途可靠，绝对分数用途需先跑基准校准。
2. **语义理解/美学/物理合理性这类"通用世界知识"维度本系统刻意不自造**——只做封闭清单的载体（人工或外部 VLM），系统的智能边界由 YAML 的完备性而非参数规模决定。
3. 评测对象不限于 Sora/Seedance 类生成网络：手绘逐帧、3D 建模、物理仿真沙盘等"工业流水线合成"产物同样可评——系统只关心输出相对于给定合成-ee 锚点是否忠实。
4. 评测结果存内存（`RESULTS`），重启即失；单机单轮评测场景足够，多轮持久化可后续接 SQLite。

## 技术栈

Python 3.12（uv 管理）· FastAPI · OpenCV（headless）· NumPy · PyYAML · Chart.js 4（CDN）
