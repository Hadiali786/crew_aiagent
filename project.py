# app.py
import os
import re
from typing import Any, List, Type
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic.config import ConfigDict
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from crewai_tools import YoutubeChannelSearchTool
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

# ---------- Load environment ----------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
DEFAULT_CHANNEL_VIDEOS_URL = os.getenv(
    "YOUTUBE_CHANNEL_VIDEOS_URL",
    "https://www.youtube.com/@codebasics/videos"
)

# ---------- Streamlit page config ----------
st.set_page_config(
    page_title="CrewAI YouTube Blog Generator",
    page_icon="🎬",
    layout="wide"
)

# ---------- Token presets ----------
TOKEN_PRESETS = {
    "Ultra-Saver (min)": {"max_tokens": 256, "temperature": 0.2},
    "Saver": {"max_tokens": 512, "temperature": 0.25},
    "Balanced": {"max_tokens": 1024, "temperature": 0.3},
    "Detailed": {"max_tokens": 2048, "temperature": 0.35},
    "Max (verbose)": {"max_tokens": 4096, "temperature": 0.4},
}

# ---------- Helper functions ----------
VIDEOS_URL_RE = re.compile(r"^https?://(www\.)?youtube\.com/[^?#]+/videos/?$", re.I)
HANDLE_EXTRACT_RE = re.compile(r"/@([^/]+)", re.I)
UCID_EXTRACT_RE = re.compile(r"/channel/(UC[0-9A-Za-z_-]{20,})", re.I)

def require_videos_url(s: str) -> str:
    s = (s or "").strip()
    if not VIDEOS_URL_RE.match(s):
        raise ValueError("Paste the FULL channel /videos URL, e.g. https://www.youtube.com/@codebasics/videos")
    return s

def strip_videos_tab(url: str) -> str:
    return re.sub(r"/videos/?$", "", url, flags=re.I)

def _mmss(seconds: float) -> str:
    s = int(seconds)
    m = s // 60
    s = s % 60
    return f"{m:02d}:{s:02d}"

def expand_query(q: str) -> List[str]:
    q_norm = (q or "").strip()
    variants = [q_norm]
    lower = q_norm.lower()
    if lower == "rag":
        variants += ["retrieval augmented generation","retrieval-augmented generation","RAG pipeline","RAG vs fine-tuning"]
    elif lower in {"llm", "llms"}:
        variants += ["large language model","large language models"]
    if " " in lower:
        variants.append(lower.replace(" ", "-"))
        variants.append(lower.replace("-", " "))
    seen = set()
    uniq = []
    for v in variants:
        if v and v.lower() not in seen:
            uniq.append(v)
            seen.add(v.lower())
    return uniq

def looks_empty_or_none(output: Any) -> bool:
    if output is None:
        return True
    if isinstance(output, (list, tuple, dict)) and len(output) == 0:
        return True
    if isinstance(output, str):
        text = output.strip().lower()
        if not text:
            return True
        if "no relevant content found" in text:
            return True
    return False

def fetch_transcript_snippets(video_id: str, terms: List[str], max_hits: int = 3) -> List[str]:
    terms_l = [t.lower() for t in terms if t]
    hits: List[str] = []
    try:
        tr = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    except (TranscriptsDisabled, NoTranscriptFound, Exception):
        return hits
    for seg in tr:
        txt = seg.get("text", "")
        if not txt: continue
        if any(t in txt.lower() for t in terms_l):
            ts = _mmss(seg.get("start", 0.0))
            hits.append(f"[{ts}] {txt}")
            if len(hits) >= max_hits: break
    return hits

def yt_dlp_channel_search(channel_base_url: str, query: str, limit: int = 10, want_snippets: bool = True) -> str:
    url = f"{channel_base_url}/videos"
    ydl_opts = {"quiet": True,"skip_download": True,"extract_flat": True,"playlistend":100}
    results_md: List[str] = []
    ql = query.lower()
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            entries = info.get("entries", []) if isinstance(info, dict) else []
            for e in entries:
                title = (e.get("title") or "").strip()
                desc = (e.get("description") or "")
                vid_id = e.get("id")
                if not vid_id or not title: continue
                hay = f"{title}\n{desc}".lower()
                expanded = expand_query(query)
                if ql in hay or any(v.lower() in hay for v in expanded if v.lower()!=ql):
                    video_url = f"https://www.youtube.com/watch?v={vid_id}"
                    md = f"- **{title}**  \n  {video_url}"
                    if want_snippets:
                        snips = fetch_transcript_snippets(vid_id, expanded[:6], max_hits=3)
                        if snips: md += "\n  " + "\n  ".join(f"• {s}" for s in snips)
                    results_md.append(md)
                    if len(results_md)>=limit: break
    except Exception as e:
        return f"yt_dlp fallback failed: {e}"
    if not results_md: return "No live fallback results."
    return "FALLBACK_RESULTS (yt_dlp live scan)\n\n" + "\n".join(results_md)

# ---------- LLM factory ----------
def make_llm(model_name: str, preset_key: str) -> LLM:
    p = TOKEN_PRESETS[preset_key]
    return LLM(model=f"groq/{model_name}", api_key=GROQ_API_KEY, temperature=p["temperature"], max_tokens=int(p["max_tokens"]))

# ---------- FixedChannelYouTubeSearchTool ----------
class SearchArgs(BaseModel):
    search_query: str = Field(..., description="Text to search in this channel")
    expand: bool = Field(default=True)
    max_variants: int = Field(default=6)
    fallback_limit: int = Field(default=6)
    fallback_snippets: bool = Field(default=True)

class FixedChannelYouTubeSearchTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    name: str = "Search YouTube Channel"
    description: str = "Search within a fixed YouTube channel."
    args_schema: Type[BaseModel] = SearchArgs

    channel_videos_url: str
    base_channel_url: str
    chosen_identifier: str
    identifier_type: str
    _inner: YoutubeChannelSearchTool

    def __init__(self, channel_videos_url: str):
        channel_videos_url = require_videos_url(channel_videos_url)
        base_channel_url = strip_videos_tab(channel_videos_url)
        handle, ucid = None, None
        m = HANDLE_EXTRACT_RE.search(base_channel_url)
        if m: handle = f"@{m.group(1)}"
        else:
            m2 = UCID_EXTRACT_RE.search(base_channel_url)
            if m2: ucid = m2.group(1)
        chosen_identifier = handle if handle else ucid
        identifier_type = "handle" if handle else "ucid"
        super().__init__(channel_videos_url=channel_videos_url, base_channel_url=base_channel_url,
                         chosen_identifier=chosen_identifier, identifier_type=identifier_type)
        self._inner = YoutubeChannelSearchTool(youtube_channel_url=base_channel_url)

    def _run(self, search_query: str, expand=True, max_variants=6, fallback_limit=6, fallback_snippets=True, **kwargs):
        out = self._inner.run(search_query=search_query)
        if not looks_empty_or_none(out): return out
        return yt_dlp_channel_search(self.base_channel_url, search_query, limit=fallback_limit, want_snippets=fallback_snippets)

# ---------- Streamlit UI ----------
st.markdown("<h1 style='text-align:center;color:#2c3e50;'>🎬 CrewAI Corporate Blog Generator</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#7f8c8d;'>Generate research briefs and polished blogs from YouTube channels</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<h2 style='color:#2c3e50;'>Controls</h2>", unsafe_allow_html=True)
    channel_videos_url = st.text_input("Channel /videos URL", value=DEFAULT_CHANNEL_VIDEOS_URL)
    model_name = st.selectbox("Model", options=[GROQ_MODEL_NAME])
    preset_key = st.radio("Token preset", options=list(TOKEN_PRESETS.keys()), index=2)
    search_depth = st.slider("Search depth (top N videos)", 1, 10, 3)
    enable_memory = st.checkbox("Enable agent memory", value=False)
    expand_queries = st.checkbox("Expand queries if empty", value=True)
    max_variants = st.slider("Max expansion variants", 1, 10, 6)
    fallback_limit = st.slider("Live fallback max results", 1, 12, 6)
    fallback_snippets = st.checkbox("Include transcript snippets", value=True)

topic = st.text_input("Topic for the blog", value="What is AI?")
run_clicked = st.button("▶️ Generate Blog")

# ---------- Run agents ----------
def build_agents(search_tool: FixedChannelYouTubeSearchTool, llm_obj: LLM, memory: bool):
    researcher = Agent(role="Blog Researcher", backstory="Expert in AI content research.", goal="Collect key points & transcript snippets.", tools=[search_tool], verbose=True, memory=memory, allow_delegation=True, llm=llm_obj)
    writer = Agent(role="Blog Writer", backstory="Converts research into structured blog.", goal="Write a polished blog post.", tools=[search_tool], verbose=True, memory=memory, allow_delegation=False, llm=llm_obj)
    return researcher, writer

def build_tasks(researcher: Agent, writer: Agent, search_tool: FixedChannelYouTubeSearchTool, top_n: int):
    research_task = Task(description=f"Search top {top_n} videos for '{topic}' and extract key points.", expected_output="Research brief markdown.", tools=[search_tool], agent=researcher, output_file="research-brief.md")
    write_task = Task(description="Write structured blog post from research brief.", expected_output="Markdown blog post.", tools=[search_tool], agent=writer, output_file="new-blog-post.md")
    return research_task, write_task

def run_crew(channel_videos_url_in: str):
    fixed_tool = FixedChannelYouTubeSearchTool(channel_videos_url_in)
    llm_obj = make_llm(model_name, preset_key)
    researcher, writer = build_agents(fixed_tool, llm_obj, enable_memory)
    research_task, write_task = build_tasks(researcher, writer, fixed_tool, search_depth)
    crew = Crew(agents=[researcher, writer], tasks=[research_task, write_task], process=Process.sequential, memory=enable_memory, cache=True, max_rpm=100, share_crew=True)
    return crew.kickoff(inputs={"topic": topic,"expand": expand_queries,"max_variants": max_variants,"fallback_limit": fallback_limit,"fallback_snippets": fallback_snippets})

if run_clicked:
    try:
        videos_url = require_videos_url(channel_videos_url)
    except ValueError as ve:
        st.error(str(ve))
        st.stop()
    try:
        with st.spinner("Running agents… This may take a minute..."):
            final_output = run_crew(videos_url)
        st.success("Agents finished successfully!")

        # Columns for Research / Blog
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📝 Research Brief")
            if os.path.exists("research-brief.md"):
                with open("research-brief.md","r",encoding="utf-8") as f: brief_text=f.read()
                st.markdown(brief_text)
                st.download_button("Download research-brief.md", brief_text, "research-brief.md", "text/markdown")
            else: st.info("No research brief generated.")
        with col2:
            st.subheader("✍️ Blog Post")
            if os.path.exists("new-blog-post.md"):
                with open("new-blog-post.md","r",encoding="utf-8") as f: blog_text=f.read()
                st.markdown(blog_text)
                st.download_button("Download blog.md", blog_text, "new-blog-post.md", "text/markdown")
            else: st.info("No blog generated.")

        st.divider()
        st.subheader("🔧 Raw Output / Logs")
        st.code(str(final_output))

    except Exception as e:
        st.error("Error running agents or fetching channel data")
        st.exception(e)




