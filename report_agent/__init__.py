"""Report Generation Agent.

An intelligent pipeline that researches any topic (ReAct agent with web tools),
plans an outline, writes detailed sections *in parallel*, and compiles a
professional report — powered by a locally hosted LLM (SGLang, OpenAI-compatible
API). Finished reports are persisted to SQLite and can be served through a
FastAPI server (see ``app.py`` at the project root).
"""

__version__ = "0.2.0"

from .config import Settings
from .graph import build_report_graph
from .persistence import ReportStore

__all__ = ["Settings", "build_report_graph", "ReportStore", "__version__"]
