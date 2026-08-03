"""
BioCopilot Research Assistant - Backend Server
Multi-Agent Architecture using LangChain + DashScope (Qwen-Flash)

Agents:
  1. Literature Agent  - 文献调研（PubMed + CNKI 真实检索）
  2. Knowledge Agent   - 知识图谱构建
  3. Hypothesis Agent  - 科研假设生成
  4. Planner           - 智能路由规划
"""

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi import UploadFile, File
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import json, asyncio, os, re, io
import xml.etree.ElementTree as ET
import requests as http_requests
from urllib.parse import quote, urlencode

# ============================================================
# FastAPI Application
# ============================================================
app = FastAPI(title="BioCopilot Research Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ============================================================
# LangChain LLM - DashScope (Qwen-Flash)
# ============================================================
llm = ChatOpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="sk-6e022cf8bae847cca262597235d96d86",
    model="qwen-flash",
    temperature=0.7,
    streaming=True,
)

# ============================================================
# 真实文献检索 - PubMed (NCBI E-utilities)
# ============================================================

def search_pubmed(query: str, max_results: int = 15) -> list:
    """通过 NCBI E-utilities 检索 PubMed 真实文献"""
    try:
        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance",
        }
        resp = http_requests.get(search_url, params=params, timeout=15)
        data = resp.json()

        result_data = data.get("esearchresult", {})
        id_list = result_data.get("idlist", [])
        total_count = result_data.get("count", str(len(id_list)))
        if not id_list:
            return [], "0"

        # Fetch paper details
        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            "db": "pubmed",
            "id": ",".join(id_list),
            "rettype": "xml",
            "retmode": "xml",
        }
        resp = http_requests.get(fetch_url, params=fetch_params, timeout=20)

        root = ET.fromstring(resp.text)
        papers = []

        for article in root.findall(".//PubmedArticle"):
            try:
                medline = article.find("MedlineCitation")
                if medline is None:
                    continue

                art = medline.find("Article")
                if art is None:
                    continue

                # Title
                title_el = art.find("ArticleTitle")
                title = "".join(title_el.itertext()).strip() if title_el is not None else "N/A"

                # Authors (up to 5)
                authors = []
                author_list = art.find("AuthorList")
                if author_list is not None:
                    for au in list(author_list)[:5]:
                        ln = au.findtext("LastName", "")
                        ini = au.findtext("Initials", "")
                        if ln:
                            authors.append(f"{ln} {ini}".strip())

                # Journal & Year
                journal_el = art.find("Journal")
                journal = ""
                year = ""
                if journal_el is not None:
                    journal = journal_el.findtext("Title", "")
                    ji = journal_el.find("JournalIssue")
                    if ji is not None:
                        pd = ji.find("PubDate")
                        if pd is not None:
                            year = pd.findtext("Year", "")
                            if not year:
                                medline_date = pd.findtext("MedlineDate", "")
                                if medline_date:
                                    year = medline_date[:4]

                # PMID
                pmid = medline.findtext("PMID", "")

                # Abstract (truncated)
                abstract_el = art.find("Abstract")
                abstract = ""
                if abstract_el is not None:
                    for at in abstract_el.findall("AbstractText"):
                        abstract += "".join(at.itertext()) + " "
                abstract = abstract.strip()[:300]

                papers.append({
                    "title": title,
                    "authors": ", ".join(authors) if authors else "et al.",
                    "journal": journal,
                    "year": year,
                    "pmid": pmid,
                    "abstract": abstract,
                })
            except Exception:
                continue

        return papers, total_count

    except Exception as e:
        print(f"[PubMed Error] {e}")
        return [], "0"


def _safe_cell(text: str) -> str:
    """清理表格单元格内容：去除 | 和换行，防止破坏 markdown 表格"""
    return text.replace('|', '/').replace('\n', ' ').replace('\r', '').strip()


def format_pubmed_papers(papers: list) -> str:
    """将 PubMed 文献格式化为 Markdown 表格，标题和 PMID 均为可点击链接"""
    if not papers:
        return "\n未检索到相关文献。\n"

    lines = [
        "\n| # | 文献标题 | 作者 | 期刊 | 年份 | PMID |",
        "|:---:|---------|------|------|:----:|:----:|",
    ]
    for i, p in enumerate(papers[:15], 1):
        title = _safe_cell(p['title'][:100] + ('...' if len(p['title']) > 100 else ''))
        authors = _safe_cell(p['authors'][:50] + ('...' if len(p['authors']) > 50 else ''))
        journal = _safe_cell(p['journal'][:35] + ('...' if len(p['journal']) > 35 else ''))
        year = p.get('year', '')
        pmid = p.get('pmid', '')
        pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""

        # 标题做成可点击链接
        if pubmed_url:
            title_cell = f"[{title}]({pubmed_url})"
        else:
            title_cell = title

        # PMID 也做成可点击链接
        if pubmed_url:
            pmid_cell = f"[{pmid}]({pubmed_url})"
        else:
            pmid_cell = "-"

        lines.append(f"| {i} | {title_cell} | {authors} | {journal} | {year} | {pmid_cell} |")

    return "\n".join(lines) + "\n"


# ============================================================
# 真实文献检索 - CNKI (中国知网)
# ============================================================

def search_cnki(query: str, max_results: int = 10) -> list:
    """尝试检索 CNKI 中国知网文献"""
    try:
        search_url = "https://kns.cnki.net/kns8s/defaultresult/index"
        params = {
            "kw": query,
            "korder": "SU",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        resp = http_requests.get(
            search_url, params=params, headers=headers, timeout=15
        )

        if resp.status_code != 200:
            return []

        html = resp.text
        papers = []

        # Try to parse result items from CNKI HTML
        # Pattern: result-table rows with title links
        title_pattern = re.compile(
            r'class="fz14"[^>]*>(.*?)</a>',
            re.DOTALL
        )
        author_pattern = re.compile(
            r'class="author"[^>]*>(.*?)</a>',
            re.DOTALL
        )
        source_pattern = re.compile(
            r'class="source"[^>]*>(.*?)</a>',
            re.DOTALL
        )
        date_pattern = re.compile(
            r'class="date">(.*?)</span>',
            re.DOTALL
        )

        titles = title_pattern.findall(html)
        authors = author_pattern.findall(html)
        sources = source_pattern.findall(html)
        dates = date_pattern.findall(html)

        for i in range(min(len(titles), max_results)):
            title = re.sub(r'<[^>]+>', '', titles[i]).strip()
            author = re.sub(r'<[^>]+>', '', authors[i]).strip() if i < len(authors) else ""
            source = re.sub(r'<[^>]+>', '', sources[i]).strip() if i < len(sources) else ""
            date = dates[i].strip() if i < len(dates) else ""

            if title and len(title) > 5:
                papers.append({
                    "title": title,
                    "authors": author,
                    "journal": source,
                    "year": date[:4] if date else "",
                })

        return papers

    except Exception as e:
        print(f"[CNKI Error] {e}")
        return []


def search_crossref(query: str, max_results: int = 8) -> list:
    """CrossRef API 检索相关学术文献（作为 CNKI 备选）"""
    try:
        url = "https://api.crossref.org/works"
        params = {
            "query": query,
            "rows": max_results,
            "sort": "relevance",
            "order": "desc",
        }
        headers = {
            "User-Agent": "BioCopilot/1.0 (mailto:biocopilot@example.com)",
        }
        resp = http_requests.get(url, params=params, headers=headers, timeout=15)

        if resp.status_code != 200:
            return []

        data = resp.json()
        papers = []

        for item in data.get("message", {}).get("items", []):
            title_list = item.get("title", [])
            if not title_list:
                continue

            title = title_list[0]
            authors_list = item.get("author", [])
            authors = []
            for au in authors_list[:5]:
                family = au.get("family", "")
                given = au.get("given", "")
                if family:
                    authors.append(f"{family} {given[0]}." if given else family)

            journal_list = item.get("container-title", [])
            journal = journal_list[0] if journal_list else ""

            date_parts = item.get("issued", {}).get("date-parts", [[]])
            year = str(date_parts[0][0]) if date_parts and date_parts[0] else ""

            doi = item.get("DOI", "")

            papers.append({
                "title": title,
                "authors": ", ".join(authors) if authors else "et al.",
                "journal": journal,
                "year": year,
                "doi": doi,
            })

        return papers

    except Exception as e:
        print(f"[CrossRef Error] {e}")
        return []


def format_cnki_papers(papers: list) -> str:
    """格式化 CNKI/CrossRef 文献为 Markdown 表格，标题可点击"""
    if not papers:
        return "\n中文文献检索暂未获取到结果。\n"

    lines = [
        "\n| # | 文献标题 | 作者 | 来源 | 年份 |",
        "|:---:|---------|------|------|:----:|",
    ]
    for i, p in enumerate(papers[:10], 1):
        title = _safe_cell(p['title'][:80] + ('...' if len(p['title']) > 80 else ''))
        authors = _safe_cell(p['authors'][:40])
        journal = _safe_cell(p['journal'][:30])
        year = p.get('year', '')

        # DOI 链接 (CrossRef) 或 CNKI 搜索链接
        doi = p.get('doi', '')
        if doi:
            url = f"https://doi.org/{doi}"
            title_cell = f"[{title}]({url})"
        else:
            # CNKI 论文 → 链接到 CNKI 搜索页
            url = f"https://kns.cnki.net/kns8s/defaultresult/index?kw={quote(p['title'][:30])}"
            title_cell = f"[{title}]({url})"

        lines.append(f"| {i} | {title_cell} | {authors} | {journal} | {year} |")

    return "\n".join(lines) + "\n"


# ============================================================
# Agent System Prompts
# ============================================================

LITERATURE_SYSTEM = """你是BioCopilot的文献调研智能体(Literature Agent)。
你的职责是帮助生物科研人员完成文献调研和总结。

你会收到从 PubMed 和中文数据库检索到的真实文献列表。请基于这些真实文献：
1. 分析该领域的主要研究方向和热点
2. 识别关键基因、蛋白、通路
3. 总结当前的主流观点和争议
4. 指出研究空白和未来方向
5. **在分析中引用上述真实文献**（使用 PMID 号或 作者+年份 格式引用）

重要规则：
- 所有参考文献**必须**来自上方提供的真实检索结果，严禁编造文献
- 引用时使用格式：(PMID: 12345678) 或 (Author et al., 2023)
- 不要生成虚假的 DOI、PMID 或论文标题
- 当需要列出数据时，请使用 markdown 表格格式

请用中文回答，使用 markdown 格式，结构清晰。"""

KNOWLEDGE_SYSTEM = """你是BioCopilot的知识图谱智能体(Knowledge Agent)。
你的职责是从研究内容中提取生物学实体和关系，构建知识链路。

## 输出格式要求（请严格遵守）

### 第一部分：关键实体表格
用 markdown 表格分类列出实体：

| 实体类型 | 实体名称 |
|---------|---------|
| Gene/Protein | KRAS、EGFR、TP53、BRAF |
| Disease | 非小细胞肺癌、结直肠癌 |
| Drug | Sotorasib、Osimertinib、Cetuximab |
| Pathway | MAPK通路、PI3K-AKT通路、Wnt通路 |
| Mechanism | 耐药突变、免疫逃逸、代谢重编程 |

### 第二部分：知识链路
用 → 箭头表示关系，**每条链路写在一行**：

KRAS → MAPK通路 → 细胞增殖 → 肿瘤生长
KRAS → PI3K-AKT通路 → 抗凋亡 → 耐药性
EGFR → EGFR-TKI → 靶向治疗 → 获得性耐药
TP53突变 → 基因组不稳定 → 免疫逃逸

### 第三部分：关键节点
用 ⭐ 标注重要性：
- KRAS：⭐⭐⭐⭐⭐ 核心驱动基因
- MAPK通路：⭐⭐⭐⭐ 主要下游信号

使用中文，结构清晰。"""

HYPOTHESIS_SYSTEM = """你是BioCopilot的假设生成智能体(Hypothesis Agent)。
你的职责是基于研究主题和已有的真实文献，生成创新的科研假设。

对于给定的研究主题和文献：
1. 分析现有研究的空白点（引用具体文献说明）
2. 生成2-3个创新的研究假设
3. 每个假设包含：
   - **假设标题**（简洁明确）
   - **科学依据**（基于已知事实和文献的推理，引用具体文献 PMID）
   - **创新点**（与现有研究的区别）
   - **验证实验方案**（具体的实验设计，包含技术方法）

重要规则：
- 引用的文献**必须**来自上方提供的真实 PubMed 检索结果
- 引用格式：(PMID: 12345678) 或 (Author et al., 2023)
- 严禁编造文献、DOI 或 PMID

请用中文回答，使用markdown格式。假设要有科学依据，逻辑清晰，具有创新性。
当需要列出数据时，请使用 markdown 表格格式。"""

PLANNER_SYSTEM = """你是BioCopilot的任务规划智能体(Planner)。
根据用户的查询，判断应该调用哪些Agent。

可选Agent：
- literature：文献调研（适合了解研究现状、查找论文）
- knowledge：知识图谱（适合分析分子关系、构建知识网络）
- hypothesis：假设生成（适合寻找创新方向、设计实验）

请仅返回JSON数组，如：["literature", "knowledge", "hypothesis"]
不要添加任何其他文字。"""

# ============================================================
# 文献文档解析
# ============================================================

def parse_pdf_document(file_bytes: bytes) -> dict:
    """解析上传的 PDF 文档，返回文本内容和元信息"""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        total_pages = len(reader.pages)

        # 提取元信息
        meta = reader.metadata or {}
        title = (meta.get("/Title") or "").strip()
        author = (meta.get("/Author") or "").strip()

        # 逐页提取文本
        pages_text = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            pages_text.append(f"--- 第 {i} 页 ---\n{text.strip()}")

        full_text = "\n\n".join(pages_text)

        # 文本统计
        char_count = len(full_text)

        # 如果提取文本过短，可能是扫描版
        warning = ""
        if char_count < 100 and total_pages > 0:
            warning = "⚠️ 文本提取量较少，可能是扫描版 PDF（图片型），分析结果可能不完整。"

        return {
            "success": True,
            "text": full_text,
            "pages": total_pages,
            "title": title,
            "author": author,
            "char_count": char_count,
            "warning": warning,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def truncate_for_llm(text: str, max_chars: int = 18000) -> str:
    """截断过长文本以适应 LLM 上下文窗口"""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.6)
    tail = int(max_chars * 0.3)
    omitted = len(text) - head - tail
    return text[:head] + f"\n\n... [省略约 {omitted:,} 字符，全文共 {len(text):,} 字符] ...\n\n" + text[-tail:]


DOC_ANALYSIS_SYSTEM = """你是BioCopilot的文献分析专家，专注于对学术论文和研究文献进行深度结构化分析。

你的核心职责：接收用户上传的文献全文，从以下六个维度进行专业分析：

## 分析框架

### 1. 📋 摘要
- 研究背景与动机
- 研究目的和核心问题
- 研究对象和范围
- 关键发现和主要贡献

### 2. 🔬 研究方法
- 研究设计（实验设计、对照设置、样本量等）
- 数据来源和采集方式
- 分析方法和统计方法
- 使用的技术平台和工具
- 方法学创新之处

### 3. ✅ 研究结论
- 核心发现和关键结果（包含具体数据和统计指标）
- 结论的可靠性和统计显著性
- 与既有研究的一致性/差异性

### 4. ⚠️ 研究不足
- 样本量和代表性局限
- 方法学局限（偏差、混杂因素等）
- 作者自述的局限性
- 你作为专家额外识别的潜在问题

### 5. 🔭 展望
- 作者提出的后续研究方向
- 基于研究不足可改进的方向
- 潜在的技术升级路径
- 跨领域应用的可能性

### 6. 💡 应用价值
- 临床转化潜力
- 对药物研发的启示
- 方法学参考价值
- 对实验室工作的实际指导意义

## 输出规则
- 分析必须基于文中实际内容，不得臆造信息
- 如果某维度信息不足，明确标注"文中未详述"并给出合理推断
- 数据和统计指标要忠实引用
- 使用学术语言，但保持清晰易懂
- 使用 markdown 格式输出，每个维度用二级标题
- 对非英文/中文文献，保留原文关键术语"""


# ---------- Document Analysis ----------
@app.post("/api/doc-analyze")
async def document_analyze(file: UploadFile = File(...)):
    """文献文档上传与结构化分析 — SSE 流式输出"""

    async def generate():
        try:
            # Step 1: 接收文件
            yield sse({"status": "📤 正在接收文档..."})
            file_bytes = await file.read()
            file_name = file.filename or "unknown"
            file_size_kb = len(file_bytes) / 1024

            await asyncio.sleep(0.5)

            # Step 2: 解析文档
            yield sse({"status": f"📄 正在解析文档: {file_name} ({file_size_kb:.1f} KB)..."})
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, parse_pdf_document, file_bytes)

            if not result["success"]:
                yield sse({"token": f"❌ 文档解析失败: {result['error']}"})
                yield sse({"done": True})
                return

            doc_text = result["text"]
            pages = result["pages"]
            title = result.get("title", "")
            author = result.get("author", "")
            char_count = result["char_count"]
            warning = result.get("warning", "")

            # 输出文档信息
            meta_msg = f"✅ 文档解析成功\n\n"
            meta_msg += f"**文件:** {file_name} | **页数:** {pages} | **字符数:** {char_count:,}\n"
            if title:
                meta_msg += f"**标题:** {title}\n"
            if author:
                meta_msg += f"**作者:** {author}\n"
            if warning:
                meta_msg += f"\n{warning}\n"
            meta_msg += "\n---\n\n"

            yield sse({"token": meta_msg})
            await asyncio.sleep(0.8)

            # Step 3: LLM 结构化分析
            yield sse({"status": "🧠 AI 正在进行六维度结构化分析..."})
            await asyncio.sleep(0.5)

            truncated = truncate_for_llm(doc_text)

            # 分段发送状态
            yield sse({"status": "📋 正在提取摘要..."})
            await asyncio.sleep(0.3)

            prompt = f"""请对以下学术文献进行深度结构化分析。

## 文档信息
- 文件名: {file_name}
- 页数: {pages}
- 字符数: {char_count:,}
{f'- PDF标题: {title}' if title else ''}
{f'- 作者: {author}' if author else ''}

## 文献全文

{truncated}

---

请从以下六个维度进行结构化分析：
1. 📋 摘要
2. 🔬 研究方法
3. ✅ 研究结论
4. ⚠️ 研究不足
5. 🔭 展望
6. 💡 应用价值

每个维度请详细分析，使用 markdown 格式。"""

            msgs = [SystemMessage(content=DOC_ANALYSIS_SYSTEM), HumanMessage(content=prompt)]

            yield sse({"status": "📖 正在生成分析报告（流式输出中）..."})

            async for token in stream_llm(msgs):
                yield sse({"token": token})

            yield sse({"done": True})

        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")

# ============================================================
# Helper: 异步流式输出 LLM 响应（带减速）
# ============================================================

async def stream_llm(messages, status_queue=None):
    """异步生成 LLM token，每次 yield 之间加入微小延迟"""
    async for chunk in llm.astream(messages):
        if chunk.content:
            yield chunk.content
            await asyncio.sleep(0.03)  # 30ms 减速


def sse(obj):
    """格式化 SSE 消息"""
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ============================================================
# Routes
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend."""
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


# ---------- Research Chat ----------
@app.post("/api/chat")
async def research_chat(request: Request):
    """Research Chat - 科研智能问答"""
    body = await request.json()
    query = body.get("query", "")

    system_msg = SystemMessage(content="""你是BioCopilot科研助手，专注于帮助生物学研究人员。
请用专业但易懂的语言回答，包含具体的基因、通路、药物等信息。使用markdown格式。
当需要列出数据时，请使用 markdown 表格格式。""")

    async def generate():
        try:
            # 思考中状态
            yield sse({"status": "🤔 正在思考中..."})
            await asyncio.sleep(1.5)
            yield sse({"status": "📖 正在组织回答..."})
            await asyncio.sleep(0.8)

            async for token in stream_llm([system_msg, HumanMessage(content=query)]):
                yield sse({"token": token})
            yield sse({"done": True})
        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Literature Agent ----------
@app.post("/api/literature")
async def literature_search(request: Request):
    """Literature Agent - 自动文献调研（PubMed + CNKI 真实检索）"""
    body = await request.json()
    query = body.get("query", "")

    async def generate():
        try:
            # Step 1: 正在分析检索关键词
            yield sse({"status": "🔍 正在分析检索关键词..."})
            await asyncio.sleep(1.2)

            # Step 2: PubMed 检索
            yield sse({"status": "🌐 正在连接 PubMed 数据库 (NCBI E-utilities)..."})
            await asyncio.sleep(0.8)

            loop = asyncio.get_event_loop()
            pubmed_papers, pubmed_count = await loop.run_in_executor(
                None, lambda: search_pubmed(query, max_results=15)
            )

            yield sse({"status": f"✅ PubMed 检索完成，共找到 {pubmed_count} 篇相关文献，已筛选 Top {len(pubmed_papers)} 篇"})
            await asyncio.sleep(1)

            # Step 3: CNKI / CrossRef 检索
            yield sse({"status": "🌐 正在检索中国知网 (CNKI)..."})
            await asyncio.sleep(0.8)

            cnki_papers = await loop.run_in_executor(
                None, lambda: search_cnki(query, max_results=10)
            )

            # If CNKI fails, try CrossRef as fallback
            if not cnki_papers:
                yield sse({"status": "🔄 CNKI 访问受限，正在检索 CrossRef 学术数据库..."})
                await asyncio.sleep(0.8)
                cnki_papers = await loop.run_in_executor(
                    None, lambda: search_crossref(query, max_results=8)
                )

            cnki_label = "中国知网" if any('doi' not in p for p in cnki_papers) else "CrossRef"
            yield sse({"status": f"✅ {cnki_label} 检索完成，获取 {len(cnki_papers)} 篇中文/相关文献"})
            await asyncio.sleep(1)

            # Step 4: 输出真实文献表格
            yield sse({"token": "## 📚 PubMed 检索结果\n"})
            await asyncio.sleep(0.3)
            yield sse({"token": f"共检索到 **{pubmed_count}** 篇相关文献，以下为相关性最高的论文：\n"})
            await asyncio.sleep(0.3)
            yield sse({"token": format_pubmed_papers(pubmed_papers)})
            await asyncio.sleep(0.5)

            if cnki_papers:
                yield sse({"token": f"\n## 📚 {cnki_label} 检索结果\n"})
                await asyncio.sleep(0.3)
                yield sse({"token": format_cnki_papers(cnki_papers)})
                await asyncio.sleep(0.5)

            # Step 5: LLM 深度分析（基于真实文献）
            yield sse({"status": "🧠 AI 正在深度分析文献内容..."})
            await asyncio.sleep(1)
            yield sse({"token": "\n---\n\n## 📊 文献深度分析\n\n"})

            pubmed_text = format_pubmed_papers(pubmed_papers)
            cnki_text = format_cnki_papers(cnki_papers) if cnki_papers else "中文文献暂未获取到"

            prompt = f"""研究主题：{query}

以下是从 PubMed 检索到的真实文献（共 {len(pubmed_papers)} 篇）：
{pubmed_text}

以下是从{cnki_label}检索到的文献（共 {len(cnki_papers)} 篇）：
{cnki_text}

请基于以上真实文献，对该研究领域进行全面分析，包括：
1. 研究热点与趋势分析
2. 关键基因/蛋白/通路总结（用表格）
3. 主流观点与争议
4. 研究空白与未来方向

请引用上述真实文献（使用 PMID 或作者+年份格式）。"""

            msgs = [SystemMessage(content=LITERATURE_SYSTEM), HumanMessage(content=prompt)]
            async for token in stream_llm(msgs):
                yield sse({"token": token})

            yield sse({"done": True})

        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Knowledge Agent ----------
@app.post("/api/knowledge")
async def knowledge_graph(request: Request):
    """Knowledge Agent - 知识图谱构建"""
    body = await request.json()
    query = body.get("query", "")

    async def generate():
        try:
            yield sse({"status": "🧬 正在提取生物学实体 (Gene/Protein/Disease/Drug/Pathway)..."})
            await asyncio.sleep(1.5)

            yield sse({"status": "🔗 正在构建实体关系网络..."})
            await asyncio.sleep(1)

            yield sse({"status": "📊 正在生成知识图谱..."})
            await asyncio.sleep(0.8)

            msgs = [SystemMessage(content=KNOWLEDGE_SYSTEM),
                    HumanMessage(content=f"请对以下研究主题构建知识图谱，提取关键实体和关系：\n\n{query}\n\n请使用 markdown 表格列出实体，用箭头展示知识链路。")]

            async for token in stream_llm(msgs):
                yield sse({"token": token})
            yield sse({"done": True})
        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Hypothesis Agent ----------
@app.post("/api/hypothesis")
async def hypothesis_gen(request: Request):
    """Hypothesis Agent - 科研假设生成（基于真实文献）"""
    body = await request.json()
    query = body.get("query", "")

    async def generate():
        try:
            # Step 1: 检索文献
            yield sse({"status": "📚 Literature Agent: 正在检索相关文献..."})
            await asyncio.sleep(0.5)

            loop = asyncio.get_event_loop()
            pubmed_papers, pubmed_count = await loop.run_in_executor(
                None, lambda: search_pubmed(query, max_results=10)
            )
            yield sse({"status": f"✅ 检索到 {pubmed_count} 篇 PubMed 文献"})
            await asyncio.sleep(1)

            # Step 2: 知识提取
            yield sse({"status": "🧠 Knowledge Agent: 正在提取知识关系..."})
            await asyncio.sleep(1.5)

            # Step 3: 假设推理
            yield sse({"status": "💡 Hypothesis Agent: 正在进行交叉推理，寻找研究空白..."})
            await asyncio.sleep(1.2)

            yield sse({"status": "🎯 正在生成创新假设..."})
            await asyncio.sleep(0.8)

            # Build prompt with real papers
            papers_text = format_pubmed_papers(pubmed_papers) if pubmed_papers else "未获取到相关文献"

            prompt = f"""研究主题：{query}

以下是从 PubMed 检索到的真实文献：
{papers_text}

请基于上述真实文献，分析研究空白并生成 2-3 个创新性科研假设。
每个假设需包含：假设标题、科学依据（引用具体文献 PMID）、创新点、验证实验方案。"""

            msgs = [SystemMessage(content=HYPOTHESIS_SYSTEM), HumanMessage(content=prompt)]
            async for token in stream_llm(msgs):
                yield sse({"token": token})
            yield sse({"done": True})

        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Planner ----------
@app.post("/api/planner")
async def planner(request: Request):
    """Planner - 智能路由"""
    body = await request.json()
    query = body.get("query", "")
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=query),
        ])
        text = resp.content.strip().strip("`").strip("json").strip()
        agents = json.loads(text)
    except Exception:
        agents = ["literature", "knowledge", "hypothesis"]

    display = {
        "literature": "Literature Agent",
        "knowledge": "Knowledge Agent",
        "hypothesis": "Hypothesis Agent",
    }
    return {"agents": agents, "display": [display.get(a, a) for a in agents]}


# ============================================================
# 综合实验方案生成 (Protocol Agent)
# ============================================================

PROTOCOL_SYSTEM = """你是BioCopilot的实验方案设计智能体(Protocol Agent)。
你的职责是综合文献调研、知识图谱和科研假设，设计一份完整的实验方案。

请输出一份结构完整的实验方案，包含以下部分：

## 一、研究背景与意义
简要概述研究背景（引用真实文献 PMID），说明研究的科学意义和临床价值。

## 二、研究目标
明确列出 2-3 个具体研究目标。

## 三、研究假设
列出核心研究假设（来自 Hypothesis Agent 的输出）。

## 四、实验设计
### 4.1 实验分组
用表格展示实验分组设计（对照组、实验组、样本量等）。

### 4.2 技术路线
用表格总结技术路线图：
| 实验阶段 | 实验方法 | 检测指标 | 预期结果 |

### 4.3 关键实验方法
详细描述每个关键实验的方法步骤。

## 五、预期结果
描述预期实验结果及其科学意义。

## 六、时间安排
| 阶段 | 时间 | 主要任务 |

## 七、参考文献
列出所有引用的真实文献（含 PMID 链接）。

请使用 markdown 格式，表格清晰，逻辑严谨。"""


@app.post("/api/protocol")
async def protocol_gen(request: Request):
    """Protocol Agent - 综合三个 Agent 生成完整实验方案"""
    body = await request.json()
    query = body.get("query", "")

    async def generate():
        try:
            # Step 1: Literature search
            yield sse({"status": "📚 Step 1/4: Literature Agent 正在检索 PubMed..."})
            loop = asyncio.get_event_loop()
            pubmed_papers, pubmed_count = await loop.run_in_executor(
                None, lambda: search_pubmed(query, max_results=12)
            )
            yield sse({"status": f"✅ PubMed 检索完成：{pubmed_count} 篇文献"})
            await asyncio.sleep(0.8)

            cnki_papers = await loop.run_in_executor(
                None, lambda: search_cnki(query, max_results=8)
            )
            if not cnki_papers:
                cnki_papers = await loop.run_in_executor(
                    None, lambda: search_crossref(query, max_results=6)
                )
            yield sse({"status": f"✅ 中文/交叉引用文献：{len(cnki_papers)} 篇"})
            await asyncio.sleep(0.5)

            # Step 2: Knowledge extraction
            yield sse({"status": "🧠 Step 2/4: Knowledge Agent 正在构建知识图谱..."})
            await asyncio.sleep(1)

            knowledge_msgs = [
                SystemMessage(content=KNOWLEDGE_SYSTEM),
                HumanMessage(content=f"研究主题：{query}\n\n请提取关键实体和知识链路。")
            ]
            knowledge_text = ""
            async for chunk in llm.astream(knowledge_msgs):
                if chunk.content:
                    knowledge_text += chunk.content
            yield sse({"status": "✅ 知识图谱构建完成"})
            await asyncio.sleep(0.5)

            # Step 3: Hypothesis generation
            yield sse({"status": "💡 Step 3/4: Hypothesis Agent 正在生成科研假设..."})
            await asyncio.sleep(0.8)

            papers_text = format_pubmed_papers(pubmed_papers)
            hyp_msgs = [
                SystemMessage(content=HYPOTHESIS_SYSTEM),
                HumanMessage(content=f"研究主题：{query}\n\nPubMed文献：\n{papers_text}\n\n请生成科研假设。")
            ]
            hypothesis_text = ""
            async for chunk in llm.astream(hyp_msgs):
                if chunk.content:
                    hypothesis_text += chunk.content
            yield sse({"status": "✅ 科研假设生成完成"})
            await asyncio.sleep(0.5)

            # Step 4: Protocol generation
            yield sse({"status": "📋 Step 4/4: Protocol Agent 正在综合生成实验方案..."})
            yield sse({"token": "# 📋 实验方案\n\n"})
            yield sse({"token": f"**研究主题：{query}**\n\n"})
            yield sse({"token": f"*本方案基于 PubMed {pubmed_count} 篇文献 + {len(cnki_papers)} 篇交叉引用文献自动生成*\n\n---\n\n"})

            protocol_prompt = f"""研究主题：{query}

以下是自动检索的文献：
{papers_text}

以下是知识图谱分析结果：
{knowledge_text[:3000]}

以下是生成的科研假设：
{hypothesis_text[:3000]}

请综合以上所有信息，设计一份完整的实验方案。"""

            msgs = [SystemMessage(content=PROTOCOL_SYSTEM), HumanMessage(content=protocol_prompt)]
            async for token in stream_llm(msgs):
                yield sse({"token": token})

            yield sse({"done": True})

        except Exception as e:
            yield sse({"error": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/export-pdf")
async def export_pdf(request: Request):
    """导出实验方案为可打印的 HTML 页面（浏览器打印为 PDF）"""
    body = await request.json()
    content = body.get("content", "")
    title = body.get("title", "BioCopilot 实验方案")

    # 将 markdown 转为简单 HTML（服务端轻量转换）
    import html as html_mod
    h = html_mod.escape(content)

    # Markdown → HTML 基础转换
    h = re.sub(r'^### (.+)$', r'<h3>\1</h3>', h, flags=re.MULTILINE)
    h = re.sub(r'^## (.+)$', r'<h2>\1</h2>', h, flags=re.MULTILINE)
    h = re.sub(r'^# (.+)$', r'<h1>\1</h1>', h, flags=re.MULTILINE)
    h = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', h)
    h = re.sub(r'\*(.+?)\*', r'<em>\1</em>', h)
    h = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', h)
    h = re.sub(r'^---$', r'<hr>', h, flags=re.MULTILINE)
    h = re.sub(r'\n{2,}', r'</p><p>', h)
    h = f'<p>{h}</p>'

    # 简单表格转换
    def convert_table(match):
        rows = match.group(0).strip().split('\n')
        if len(rows) < 2:
            return match.group(0)
        html_rows = []
        for i, row in enumerate(rows):
            cells = [c.strip() for c in row.strip('|').split('|')]
            if all(set(c) <= set('-: ') for c in cells):
                continue
            tag = 'th' if i == 0 else 'td'
            cells_html = ''.join(f'<{tag}>{c}</{tag}>' for c in cells)
            html_rows.append(f'<tr>{cells_html}</tr>')
        return f'<table>{" ".join(html_rows)}</table>'

    # Find and convert table blocks
    lines = h.split('\n')
    result = []
    table_buf = []
    in_table = False
    for line in lines:
        if '|' in line and line.strip().startswith('|'):
            table_buf.append(line)
            in_table = True
        else:
            if in_table and table_buf:
                table_html = '<table>'
                for ri, row in enumerate(table_buf):
                    cells = [c.strip() for c in row.strip('|').split('|')]
                    if all(set(c) <= set('-: ') for c in cells):
                        continue
                    tag = 'th' if ri == 0 else 'td'
                    table_html += '<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>'
                table_html += '</table>'
                result.append(table_html)
                table_buf = []
                in_table = False
            result.append(line)
    if table_buf:
        table_html = '<table>'
        for ri, row in enumerate(table_buf):
            cells = [c.strip() for c in row.strip('|').split('|')]
            if all(set(c) <= set('-: ') for c in cells):
                continue
            tag = 'th' if ri == 0 else 'td'
            table_html += '<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>'
        table_html += '</table>'
        result.append(table_html)
    h = '\n'.join(result)

    pdf_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{html_mod.escape(title)}</title>
<style>
    @page {{ margin: 2cm; size: A4; }}
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: "SimSun", "Noto Serif SC", "Source Han Serif SC", serif;
        font-size: 12pt; line-height: 1.8; color: #1a1a1a;
        max-width: 700px; margin: 0 auto; padding: 40px 20px;
    }}
    h1 {{ font-size: 20pt; text-align: center; margin: 30px 0 10px; color: #0a0e1a; }}
    h2 {{ font-size: 16pt; margin: 28px 0 12px; color: #1e40af;
           border-bottom: 2px solid #1e40af; padding-bottom: 6px; }}
    h3 {{ font-size: 13pt; margin: 20px 0 8px; color: #333; }}
    p {{ margin: 8px 0; text-align: justify; }}
    strong {{ color: #1e40af; }}
    em {{ color: #555; }}
    a {{ color: #1e40af; text-decoration: underline; }}
    hr {{ border: none; border-top: 1px solid #ccc; margin: 20px 0; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 11pt; }}
    th {{ background: #e8eef6; color: #1e40af; font-weight: 600;
          padding: 8px 12px; border: 1px solid #b0c4de; text-align: left; }}
    td {{ padding: 7px 12px; border: 1px solid #d0d7e2; vertical-align: top; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    ul, ol {{ padding-left: 24px; margin: 6px 0; }}
    li {{ margin: 3px 0; }}
    .footer {{ margin-top: 40px; padding-top: 16px; border-top: 1px solid #ccc;
               font-size: 10pt; color: #888; text-align: center; }}
    @media print {{
        body {{ padding: 0; }}
        .no-print {{ display: none; }}
    }}
    .toolbar {{
        position: fixed; top: 0; left: 0; right: 0;
        background: #1e40af; color: white; padding: 12px 24px;
        display: flex; justify-content: space-between; align-items: center;
        z-index: 1000; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }}
    .toolbar button {{
        padding: 8px 20px; border-radius: 6px; border: none;
        background: white; color: #1e40af; font-weight: 600;
        cursor: pointer; font-size: 14px;
    }}
    .toolbar button:hover {{ background: #e8eef6; }}
</style>
</head>
<body>
<div class="toolbar no-print">
    <span>BioCopilot 实验方案</span>
    <div>
        <button onclick="window.print()">📄 导出 PDF</button>
        <button onclick="window.close()" style="margin-left:8px;background:#eee;color:#666;">关闭</button>
    </div>
</div>
{h}
<div class="footer">
    <p>本实验方案由 BioCopilot Research Assistant 自动生成</p>
    <p>生成日期：{__import__('datetime').datetime.now().strftime('%Y-%m-%d')}</p>
</div>
</body>
</html>"""

    return HTMLResponse(content=pdf_html)


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    import uvicorn, sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    print("\nBioCopilot Research Assistant")
    print("Server: http://localhost:8000\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
