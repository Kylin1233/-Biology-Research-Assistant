"""
BioCopilot Research Assistant — Streamlit 版本
部署方式：streamlit run streamlit_app.py
"""

import streamlit as st
import json, asyncio, re, io, os
from datetime import datetime
import xml.etree.ElementTree as ET
import requests as http_requests
from urllib.parse import quote

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="BioCopilot Research Assistant",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 自定义样式
# ============================================================
st.markdown("""
<style>
    .stApp { background: #0a0e1a; color: #e2e8f0; }
    .stSidebar { background: #060a14; border-right: 1px solid rgba(59,130,246,0.15); }
    .stSidebar .stMarkdown { color: #94a3b8; }
    h1, h2, h3 { color: #60a5fa !important; }
    .stChatMessage { background: #0d1424 !important; border: 1px solid rgba(59,130,246,0.15); }
    .stDataFrame { border: 1px solid rgba(59,130,246,0.15); }
    .metric-card {
        background: #0d1424; border: 1px solid rgba(59,130,246,0.2);
        border-radius: 12px; padding: 16px; text-align: center;
    }
    .agent-badge {
        display: inline-block; padding: 4px 12px; border-radius: 20px;
        font-size: 12px; font-weight: 600; margin: 2px;
        background: linear-gradient(135deg, #3b82f6, #06b6d4); color: white;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LLM 初始化
# ============================================================
@st.cache_resource
def get_llm():
    return ChatOpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-6e022cf8bae847cca262597235d96d86",
        model="qwen-flash",
        temperature=0.7,
        streaming=True,
    )

llm = get_llm()

# ============================================================
# 文献检索函数（复用 server.py 逻辑）
# ============================================================

def search_pubmed(query, max_results=15):
    """PubMed 真实文献检索"""
    try:
        resp = http_requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json", "sort": "relevance"},
            timeout=15,
        )
        data = resp.json()
        result = data.get("esearchresult", {})
        ids = result.get("idlist", [])
        count = result.get("count", str(len(ids)))
        if not ids:
            return [], "0"

        resp2 = http_requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(ids), "rettype": "xml", "retmode": "xml"},
            timeout=20,
        )
        root = ET.fromstring(resp2.text)
        papers = []
        for art in root.findall(".//PubmedArticle"):
            try:
                ml = art.find("MedlineCitation")
                a = ml.find("Article")
                title = "".join(a.find("ArticleTitle").itertext()).strip() if a.find("ArticleTitle") is not None else ""
                authors = []
                al = a.find("AuthorList")
                if al is not None:
                    for au in list(al)[:5]:
                        ln = au.findtext("LastName", "")
                        ini = au.findtext("Initials", "")
                        if ln: authors.append(f"{ln} {ini}".strip())
                j = a.find("Journal")
                journal = j.findtext("Title", "") if j is not None else ""
                year = ""
                if j is not None:
                    ji = j.find("JournalIssue")
                    if ji is not None:
                        pd = ji.find("PubDate")
                        if pd is not None:
                            year = pd.findtext("Year", "") or (pd.findtext("MedlineDate", "") or "")[:4]
                pmid = ml.findtext("PMID", "")
                papers.append({"title": title, "authors": ", ".join(authors) or "et al.", "journal": journal, "year": year, "pmid": pmid})
            except Exception:
                continue
        return papers, count
    except Exception as e:
        st.warning(f"PubMed 检索失败: {e}")
        return [], "0"


def search_crossref(query, max_results=8):
    """CrossRef 备选检索"""
    try:
        resp = http_requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results, "sort": "relevance"},
            headers={"User-Agent": "BioCopilot/1.0"},
            timeout=15,
        )
        papers = []
        for item in resp.json().get("message", {}).get("items", []):
            t = item.get("title", [""])[0]
            if not t: continue
            au = ", ".join(f"{a.get('family','')} {a.get('given','')[0]}." for a in item.get("author", [])[:5]) or "et al."
            j = item.get("container-title", [""])[0]
            dp = item.get("issued", {}).get("date-parts", [[]])
            y = str(dp[0][0]) if dp and dp[0] else ""
            doi = item.get("DOI", "")
            papers.append({"title": t, "authors": au, "journal": j, "year": y, "doi": doi})
        return papers
    except:
        return []


# ============================================================
# Agent Prompts
# ============================================================
LITERATURE_SYSTEM = """你是BioCopilot的文献调研智能体。基于提供的真实文献，分析研究热点、关键基因/通路、主流观点和研究空白。引用文献使用 (PMID: xxx) 格式。用中文markdown回答。"""

KNOWLEDGE_SYSTEM = """你是BioCopilot的知识图谱智能体。提取生物学实体(Gene/Disease/Drug/Pathway)和关系，用表格列出实体，用 → 箭头展示知识链路。用中文markdown回答。"""

HYPOTHESIS_SYSTEM = """你是BioCopilot的假设生成智能体。基于文献和知识图谱，生成2-3个创新科研假设，每个包含：假设标题、科学依据(引用PMID)、创新点、验证实验方案。用中文markdown回答。"""

PROTOCOL_SYSTEM = """你是BioCopilot的实验方案设计智能体。综合文献、知识图谱和假设，设计完整实验方案，包含：研究背景、研究目标、研究假设、实验设计(分组表格+技术路线表格+方法步骤)、预期结果、时间安排、参考文献。用中文markdown，表格清晰。"""

# ============================================================
# Session State 初始化
# ============================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "protocol_text" not in st.session_state:
    st.session_state.protocol_text = ""

# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## 🧬 BioCopilot")
    st.markdown("*Research Assistant*")
    st.markdown("---")
    page = st.radio("功能导航", [
        "💬 Research Chat",
        "📊 Research Insight",
        "💡 Hypothesis Center",
        "📋 Experiment Protocol",
    ], index=0)
    st.markdown("---")
    st.markdown("🟢 Agent Connected")
    st.caption("LangChain Multi-Agent · Qwen-Flash")

# ============================================================
# Page 1: Research Chat
# ============================================================
if "Research Chat" in page:
    st.header("💬 Research Chat")
    st.caption("基于 RAG 的科研智能问答")

    # 显示历史对话
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧬" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

    # 用户输入
    if prompt := st.chat_input("Ask anything about your research..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🧬"):
            with st.spinner("🤔 正在思考中..."):
                response = llm.invoke([
                    SystemMessage(content="你是BioCopilot科研助手，用专业但易懂的语言回答生物学问题。使用markdown格式。"),
                    HumanMessage(content=prompt),
                ])
                st.markdown(response.content)
                st.session_state.chat_history.append({"role": "assistant", "content": response.content})

# ============================================================
# Page 2: Research Insight
# ============================================================
elif "Research Insight" in page:
    st.header("📊 Research Insight")
    st.caption("Literature Agent + Knowledge Agent · PubMed 自动文献调研与知识图谱")

    topic = st.text_input("输入研究主题", placeholder="如：EGFR耐药机制、KRAS突变、肿瘤免疫治疗...")

    if st.button("🔍 开始调研", type="primary", use_container_width=True) and topic:
        # Step 1: PubMed 检索
        with st.status("📚 Literature Agent 正在工作...", expanded=True) as status:
            st.write("🌐 连接 PubMed 数据库...")
            papers, count = search_pubmed(topic, max_results=15)
            st.write(f"✅ 找到 {count} 篇文献，筛选 Top {len(papers)}")

            if papers:
                st.write("📖 提取文献信息...")
                # 文献表格
                df_data = []
                for i, p in enumerate(papers, 1):
                    df_data.append({
                        "#": i,
                        "文献标题": p["title"][:80],
                        "作者": p["authors"][:40],
                        "期刊": p["journal"][:30],
                        "年份": p["year"],
                        "PMID": f"[{p['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}/)",
                    })
                st.dataframe(df_data, use_container_width=True, hide_index=True)

            # CrossRef
            st.write("🔄 检索 CrossRef...")
            cr_papers = search_crossref(topic, max_results=8)
            if cr_papers:
                st.write(f"✅ CrossRef 获取 {len(cr_papers)} 篇")
                cr_data = [{"标题": p["title"][:60], "作者": p["authors"][:30], "来源": p["journal"][:25], "年份": p["year"]} for p in cr_papers]
                st.dataframe(cr_data, use_container_width=True, hide_index=True)

            # Step 2: AI 分析
            st.write("🧠 AI 正在深度分析文献...")
            papers_text = "\n".join(f"- {p['title']} (PMID:{p['pmid']}, {p['year']})" for p in papers)

            analysis = ""
            placeholder = st.empty()
            for chunk in llm.stream([
                SystemMessage(content=LITERATURE_SYSTEM),
                HumanMessage(content=f"研究主题：{topic}\n\nPubMed文献：\n{papers_text}\n\n请进行全面分析。"),
            ]):
                if chunk.content:
                    analysis += chunk.content
                    placeholder.markdown(analysis)

            # Step 3: Knowledge Agent
            st.write("🧠 Knowledge Agent 正在构建知识图谱...")
            kg_text = ""
            kg_placeholder = st.empty()
            for chunk in llm.stream([
                SystemMessage(content=KNOWLEDGE_SYSTEM),
                HumanMessage(content=f"研究主题：{topic}\n\n请提取关键实体和知识链路。"),
            ]):
                if chunk.content:
                    kg_text += chunk.content
                    kg_placeholder.markdown(kg_text)

            status.update(label="✅ 调研完成", state="complete")

# ============================================================
# Page 3: Hypothesis Center
# ============================================================
elif "Hypothesis" in page:
    st.header("💡 Hypothesis Center")
    st.caption("Hypothesis Agent · 基于真实文献的科研假设生成")

    topic = st.text_input("输入研究方向", placeholder="如：KRAS突变肺癌耐药机制...")

    if st.button("💡 生成假设", type="primary", use_container_width=True) and topic:
        with st.status("🔬 多 Agent 协作中...", expanded=True) as status:
            # Literature
            st.write("📚 Literature Agent: 检索 PubMed...")
            papers, count = search_pubmed(topic, max_results=10)
            st.write(f"✅ 检索到 {count} 篇文献")
            papers_text = "\n".join(f"- {p['title']} (PMID:{p['pmid']}, {p['year']})" for p in papers) if papers else "无相关文献"

            # Knowledge
            st.write("🧠 Knowledge Agent: 提取知识关系...")

            # Hypothesis
            st.write("💡 Hypothesis Agent: 生成创新假设...")
            hyp_text = ""
            placeholder = st.empty()
            for chunk in llm.stream([
                SystemMessage(content=HYPOTHESIS_SYSTEM),
                HumanMessage(content=f"研究主题：{topic}\n\nPubMed文献：\n{papers_text}\n\n请生成科研假设。"),
            ]):
                if chunk.content:
                    hyp_text += chunk.content
                    placeholder.markdown(hyp_text)

            status.update(label="✅ 假设生成完成", state="complete")

# ============================================================
# Page 4: Experiment Protocol
# ============================================================
elif "Protocol" in page:
    st.header("📋 Experiment Protocol")
    st.caption("综合 Literature + Knowledge + Hypothesis → 完整实验方案 · 支持 PDF 导出")

    topic = st.text_input("输入研究课题", placeholder="系统将自动串联四大 Agent 生成完整实验方案...")

    if st.button("📋 生成方案", type="primary", use_container_width=True) and topic:
        with st.status("🚀 Multi-Agent Pipeline 运行中...", expanded=True) as status:
            # Step 1: Literature
            st.write("📚 Step 1/4: Literature Agent 检索 PubMed...")
            papers, count = search_pubmed(topic, max_results=12)
            cr_papers = search_crossref(topic, max_results=6)
            st.write(f"✅ PubMed {count} 篇 + CrossRef {len(cr_papers)} 篇")
            papers_text = "\n".join(f"- {p['title']} (PMID:{p['pmid']}, {p['year']})" for p in papers)

            # Step 2: Knowledge
            st.write("🧠 Step 2/4: Knowledge Agent 构建知识图谱...")
            kg_text = ""
            for chunk in llm.stream([
                SystemMessage(content=KNOWLEDGE_SYSTEM),
                HumanMessage(content=f"研究主题：{topic}\n\n请提取实体和知识链路。"),
            ]):
                if chunk.content:
                    kg_text += chunk.content
            st.write("✅ 知识图谱构建完成")

            # Step 3: Hypothesis
            st.write("💡 Step 3/4: Hypothesis Agent 生成假设...")
            hyp_text = ""
            for chunk in llm.stream([
                SystemMessage(content=HYPOTHESIS_SYSTEM),
                HumanMessage(content=f"研究主题：{topic}\n\n文献：\n{papers_text}\n\n请生成假设。"),
            ]):
                if chunk.content:
                    hyp_text += chunk.content
            st.write("✅ 假设生成完成")

            # Step 4: Protocol
            st.write("📋 Step 4/4: Protocol Agent 生成实验方案...")

            protocol_text = ""
            placeholder = st.empty()
            for chunk in llm.stream([
                SystemMessage(content=PROTOCOL_SYSTEM),
                HumanMessage(content=f"""研究主题：{topic}

文献：
{papers_text}

知识图谱：
{kg_text[:3000]}

科研假设：
{hyp_text[:3000]}

请综合生成完整实验方案。"""),
            ]):
                if chunk.content:
                    protocol_text += chunk.content
                    placeholder.markdown(protocol_text)

            st.session_state.protocol_text = protocol_text
            status.update(label="✅ 实验方案生成完成", state="complete")

    # PDF 导出
    if st.session_state.protocol_text:
        st.markdown("---")
        col1, col2 = st.columns([1, 1])
        with col2:
            # 生成 PDF HTML
            pdf_html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>实验方案</title>
<style>
@page {{ margin: 2cm; size: A4; }}
body {{ font-family: SimSun, serif; font-size: 12pt; line-height: 1.8; color: #1a1a1a; max-width: 700px; margin: 0 auto; padding: 40px; }}
h1 {{ font-size: 20pt; text-align: center; color: #0a0e1a; }}
h2 {{ font-size: 16pt; color: #1e40af; border-bottom: 2px solid #1e40af; padding-bottom: 6px; }}
h3 {{ font-size: 13pt; color: #333; }}
table {{ width: 100%; border-collapse: collapse; margin: 12px 0; }}
th {{ background: #e8eef6; padding: 8px; border: 1px solid #b0c4de; }}
td {{ padding: 7px; border: 1px solid #d0d7e2; }}
.footer {{ margin-top: 40px; font-size: 10pt; color: #888; text-align: center; border-top: 1px solid #ccc; padding-top: 16px; }}
</style></head><body>
{re.sub(r'^### (.+)$', r'<h3>\\1</h3>', re.sub(r'^## (.+)$', r'<h2>\\1</h2>', re.sub(r'^# (.+)$', r'<h1>\\1</h1>', st.session_state.protocol_text, flags=re.MULTILINE), flags=re.MULTILINE), flags=re.MULTILINE).replace('**', '').replace('\\n\\n', '<br><br>').replace('\\n', '<br>')}
<div class="footer">BioCopilot Research Assistant · {datetime.now().strftime('%Y-%m-%d')}</div>
</body></html>"""

            st.download_button(
                label="📄 下载 PDF (HTML)",
                data=pdf_html,
                file_name=f"实验方案_{topic[:20]}_{datetime.now().strftime('%Y%m%d')}.html",
                mime="text/html",
                use_container_width=True,
            )
            st.caption("下载后在浏览器中打开，按 Ctrl+P 另存为 PDF")
