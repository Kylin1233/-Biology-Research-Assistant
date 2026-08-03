# 🧬 BioCopilot Research Assistant

AI 驱动的生物学科研助手，基于 LangChain 多 Agent 架构。

## ✨ 功能

| 模块 | 说明 |
|------|------|
| 💬 Research Chat | 基于 RAG 的科研智能问答 |
| 📊 Research Insight | PubMed/CNKI 真实文献检索 + 知识图谱构建 |
| 💡 Hypothesis Center | AI 驱动的创新科研假设生成 |
| 📋 Experiment Protocol | 综合多 Agent 自动生成完整实验方案，支持 PDF 导出 |

## 🏗️ 技术架构

- **后端**: FastAPI + LangChain Multi-Agent (Literature / Knowledge / Hypothesis / Protocol)
- **LLM**: 阿里云 DashScope (Qwen-Flash)
- **文献源**: PubMed (NCBI E-utilities) + CrossRef + CNKI
- **前端**: 蓝色科技风 SPA / Streamlit 双版本
- **可视化**: Canvas 力导向知识图谱

## 🚀 快速启动

### 方式一：一键启动（推荐）

Windows 下双击 `一键启动.bat` 即可。

### 方式二：手动启动（FastAPI 版本）

```bash
pip install -r requirements.txt
python server.py
# 访问 http://localhost:8000
```

### 方式三：Streamlit 版本

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
# 访问 http://localhost:8501
```

## 🌐 Streamlit Cloud 部署

1. Fork 本仓库
2. 访问 [share.streamlit.io](https://share.streamlit.io)
3. 配置：
   - **Repository**: 你的 GitHub 仓库地址
   - **Main file path**: `streamlit_app.py`
   - **Branch**: `main`
4. 点击 Deploy，等待部署完成即可访问

## 📁 项目结构

```
prototype/
├── server.py              # FastAPI 后端（完整版）
├── streamlit_app.py       # Streamlit 版本（适合云部署）
├── static/
│   └── index.html         # 前端 SPA（FastAPI 版本使用）
├── .streamlit/
│   └── config.toml        # Streamlit 配置
├── requirements.txt       # Python 依赖
├── 一键启动.bat            # Windows 快速启动脚本
└── README.md
```

## 🔧 Agent 架构

```
User Query
    ↓
Planner Agent（任务路由）
    ↓
Literature Agent（PubMed/CNKI 检索）
    ↓
Knowledge Agent（知识图谱构建）
    ↓
Hypothesis Agent（假设生成）
    ↓
Protocol Agent（实验方案输出）
```
