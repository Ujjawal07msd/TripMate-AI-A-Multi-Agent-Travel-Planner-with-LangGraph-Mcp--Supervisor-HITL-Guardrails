# ✈️ TripMate AI — Dynamic Multi-Agent Travel Planner (MCP, Supervisor, Guardrails & HITL)

**Live Demo (Part 3):** [https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com](https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com)

A production-oriented agentic travel planning system built with **LangGraph**, **FastAPI**, **Groq (`openai/gpt-oss-20b`)**, **Model Context Protocol (MCP)**, and **PostgreSQL**. TripMate AI transitions from a static, linear multi-agent pipeline to an intent-driven dynamic graph featuring **model-based input guardrails**, **supervisor routing**, **live MCP tool integrations**, **budget feasibility analysis**, and **Human-in-the-Loop (HITL)** draft review and revision.

---

## Project Evolution & Live Deployments

| Stage | Architecture & Focus | GitHub Repository | Live Demo |
| :--- | :--- | :--- | :--- |
| **Part 1 — Sequential Multi-Agent Baseline (Local Custom Tools)** | Baseline sequential LangGraph workflow using local custom Python tool functions, FastAPI backend, and PostgreSQL state persistence (`public` schema). | [GitHub Repo](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Local-custom-tools) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-b4pv.onrender.com) |
| **Part 2 — Model Context Protocol (MCP) Integration** | Replaced static local helpers with standardized MCP servers (`MultiServerMCPClient`) across remote Streamable HTTP (`Tavily`), `uvx` stdio (`AviationStack`), and custom `FastMCP` stdio (`OpenWeather`), with PostgreSQL schema isolation (`part2_mcp`). | [GitHub Repo](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-cxfz.onrender.com) |
| **Part 3 — Dynamic Supervisor, Input Guardrails, Budget Agent & HITL (This Repo)** | Added model-based input guardrails, dynamic intent-driven supervisor routing with structured constraint extraction, a dedicated budget analysis agent, resumable HITL draft review/feedback (`interrupt()` and `Command(resume=...)`), and PostgreSQL schema isolation (`part3_hitl`). | [GitHub Repo](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp--Supervisor-HITL-Guardrails) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com) |

---

## 1. Problem Definition & Architectural Evolution

### Why Naive Agent Pipelines Fall Short
1. **Unfiltered Inputs & Boundary Violations:** Passing raw user prompts straight into tool-calling agents wastes tokens on off-topic requests and exposes the system to harmful or unsafe instructions.
2. **Rigid Sequential Execution & Wasted Compute:** A fixed `A -> B -> C -> D` graph runs every specialist even when a query only asks for flights and hotels, increasing latency, external API calls, and LLM token spend.
3. **Tightly Coupled Tool Wrappers:** Hardcoding raw API calls inside each agent node makes tools harder to swap, standardize, or reuse across different agents and clients.
4. **No Human Checkpoint Before Finalization:** Generating a final travel plan in one shot leaves no opportunity for the traveler to review a draft, approve it as-is, or request targeted adjustments before final formatting.

### Three-Stage Progression
* **Part 1 — Sequential Multi-Agent Baseline (Local Custom Tools):** Baseline sequential LangGraph workflow using local custom Python tool functions, FastAPI backend, and PostgreSQL state persistence (`public` schema). ([GitHub](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Local-custom-tools) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-b4pv.onrender.com))
* **Part 2 — Model Context Protocol (MCP) Integration:** Replaced static local helpers with standardized MCP servers (`MultiServerMCPClient`) across remote Streamable HTTP (`Tavily`), `uvx` stdio (`AviationStack`), and custom `FastMCP` stdio (`OpenWeather`), with PostgreSQL schema isolation (`part2_mcp`). ([GitHub](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-cxfz.onrender.com))
* **Part 3 — Dynamic Supervisor, Input Guardrails, Budget Agent & HITL (Current Repository):** Added model-based input guardrails, dynamic intent-driven supervisor routing with structured constraint extraction, a dedicated budget analysis agent, resumable HITL draft review/feedback (`interrupt()` and `Command(resume=...)`), and PostgreSQL schema isolation (`part3_hitl`). ([GitHub](https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp--Supervisor-HITL-Guardrails) | [Live Demo](https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com))

---

## 2. Core Theoretical Concepts

### A. Stateful Agent Graphs & Reducers (`TravelState`)
* **Typed State Schema:** LangGraph models workflows as directed state graphs where each node reads from a shared `TravelState` dictionary and returns partial state updates.
* **List Reducers (`Annotated[list[AnyMessage], operator.add]`):** While scalar fields (`user_query`, `itinerary`, `budget_results`, `final_response`) overwrite with the latest node output, `messages` uses `operator.add` so conversation/execution logs append across steps rather than clobbering prior entries.
* **Structured Constraint Extraction (`trip_constraints`):** Captures `destination`, `origin`, `duration`, `budget`, `travel_style`, and `special_preferences` once at routing time so downstream specialist and itinerary nodes share structured context.

### B. Input Guardrails: Model-Based vs. Deterministic
* **Deterministic Guardrails:** Rely on regexes, keyword blocklists, or hardcoded rules. They are fast and predictable, but brittle against phrasing variations, synonyms, or multi-step jailbreaks.
* **Model-Based Guardrails:** Delegate semantic intent and safety classification to an LLM using a strict schema (`{"allowed": bool, "reason": str}`) paired with a JSON extractor (`_json_from_llm`). This handles nuanced travel relevance and harmful intent better than static rules, while a `try/except` fallback prevents transient parsing issues from breaking valid requests.
* **Early Short-Circuit Routing:** When `guardrail_allowed` is `False`, `route_from_supervisor` routes straight to `guardrail_blocked -> END`, avoiding unnecessary specialist or MCP calls.

### C. Supervisor Pattern & Conditional Routing
* **Centralized Intent Routing:** Instead of hardcoding every edge, `supervisor_agent` inspects the query, chooses only relevant specialist agents (`flight_agent`, `hotel_agent`, `weather_agent`, `budget_agent`), and always includes `itinerary_agent` to synthesize the draft.
* **Canonical Ordering & Dynamic Hopping:** Selected agents are normalized against `AGENT_ORDER` (`flight_agent -> hotel_agent -> weather_agent -> budget_agent -> itinerary_agent`) so dependencies flow in a sensible order, and `route_after_agent` skips unselected nodes dynamically.

### D. Model Context Protocol (MCP) & Transports
MCP standardizes how LLM hosts/clients discover and invoke external tools via JSON-RPC over well-defined transports:
* **`stdio` (Standard I/O):** The client spawns the MCP server as a child process and communicates over `stdin`/`stdout`. Used here for `custom_weather_mcp_server.py` (launched via `sys.executable`) and `aviationstack-mcp` (launched via `uvx`). Because the client manages the subprocess lifecycle, you do not start `custom_weather_mcp_server.py` manually in a separate terminal.
* **Streamable HTTP:** Connects to a remote MCP endpoint over HTTP (`https://mcp.tavily.com/mcp/...`), used for live web/hotel search via `tavily_search`.
* **Independent Lazy Initialization:** Each MCP server in [`mcp_client.py`](./mcp_client.py) initializes separately on demand so a failure in one server does not prevent the others from running.

### E. Human-in-the-Loop (HITL): `interrupt()`, Checkpointing & `Command(resume=...)`
* **Why Checkpointing Is Mandatory:** Pausing an agent workflow across an asynchronous human review requires saving the graph's execution state and call stack to durable storage (PostgreSQL) keyed by `thread_id` (namespaced with `hitl-` via `make_hitl_thread_id`).
* **How `interrupt()` Works:** Calling `interrupt(payload)` inside `human_approval_agent` suspends execution at that exact point and surfaces `payload` (`question`, `draft_itinerary`, `approval_request`, `selected_agents`, `supervisor_reasoning`, `expected_response`) to the API/UI layer under `__interrupt__`.
* **How `Command(resume=...)` Works:** When the user approves or submits revision feedback, `resume_travel_agent` invokes `travel_graph.invoke(Command(resume={"approved": ..., "feedback": ...}), config={"configurable": {"thread_id": thread_id}})`. LangGraph reloads the checkpoint for that `thread_id`, passes the resume value back as the return value of `interrupt()`, and continues into `final_agent`—which either polishes the approved draft or incorporates the user's feedback before producing the final 7-section response.

### F. Database Schema Isolation (`part3_hitl`)
* Reusing a single PostgreSQL database across multiple project iterations can clutter table views or mix state if `thread_id` values collide.
* Creating a dedicated schema (`part3_hitl`) and setting `options="-c search_path=part3_hitl,public"` on the `psycopg` connection scopes Part 3's checkpoint tables cleanly while keeping the same database credentials and connection string.

---

## 3. ✨ Key Features

- **Input Guardrail**: Screens user queries inside `supervisor_agent` to allow legitimate travel-planning requests (destinations, flights, hotels, weather, budgets, visas, transport, sightseeing, food, packing, itineraries) and block clearly unrelated, harmful, or illegal prompts (`guardrail_blocked_agent`).
- **Dynamic Supervisor Routing**: Extracts structured `trip_constraints` and selects only the specialist agents required for the request, always culminating in `itinerary_agent`.
- **Multi-Server MCP Integration (`mcp_client.py`)**:
  - **Tavily MCP** (`streamable_http`): Live hotel and accommodation search (`tavily_search`).
  - **AviationStack MCP** (`stdio` via `uvx aviationstack-mcp`): Airport and airline lookups (`list_airports`, `list_airlines`).
  - **Custom Weather MCP Server** (`custom_weather_mcp_server.py` over `stdio` via `FastMCP`): Current weather (`get_current_weather`) and 5-step forecast (`get_forecast`) powered by OpenWeatherMap.
- **Budget Feasibility Agent (`budget_agent`)**: Evaluates estimated cost categories, budget risk areas, money-saving suggestions, and overall trip feasibility against the extracted constraints.
- **Human-in-the-Loop (HITL) Approval**: Pauses after `itinerary_agent` via `interrupt()` and resumes via `POST /api/travel/approve` (`Command(resume=...)`) with approval or revision feedback.
- **TPM-Aware Payload Slicing**: Compactly slices MCP payloads and upstream outputs to stay under Groq's 8,000 TPM limit, with a brief pause before `final_agent`.
- **FastAPI Backend & Web UI**: Serves `templates/index.html` with quick-prompt buttons, Markdown rendering (`marked.js`), copy-to-clipboard, and PDF export (`html2pdf.js`).

---

## 4. 🧠 System Architecture & Workflow

Defined in [`backend.py`](./backend.py) using LangGraph's `StateGraph(TravelState)`:

```text
                        ┌──────────────────────┐
                        │     User Request     │
                        └──────────┬───────────┘
                                   ▼
                 ┌──────────────────────────────────┐
                 │  Supervisor + Input Guardrail    │
                 │  (Safety & Relevance Validation) │
                 └────────┬────────────────┬────────┘
                          │ Blocked        │ Allowed
                          ▼                ▼
            ┌───────────────────┐   ┌────────────────────────────┐
            │ guardrail_blocked │   │ Dynamic Agent Selection &  │
            │    (Safe Exit)    │   │ Constraint Extraction      │
            └─────────┬─────────┘   └─────────────┬──────────────┘
                      │                           ▼
                      │       ┌───────────────────────────────────────┐
                      │       │ Conditional Execution (Selected Only) │
                      │       │  • flight_agent   (AviationStack MCP) │
                      │       │  • hotel_agent    (Tavily HTTP MCP)   │
                      │       │  • weather_agent  (Custom FastMCP)    │
                      │       │  • budget_agent   (Cost & Feasibility)│
                      │       └───────────────────┬───────────────────┘
                      │                           ▼
                      │             ┌───────────────────────────┐
                      │             │      itinerary_agent      │
                      │             │  (Generates Review Draft) │
                      │             └─────────────┬─────────────┘
                      │                           ▼
                      │             ┌───────────────────────────┐
                      │             │   human_approval (HITL)   │
                      │             │  LangGraph interrupt()    │
                      │             └─────────────┬─────────────┘
                      │                           │ Command(resume=...)
                      │                           ▼
                      │             ┌───────────────────────────┐
                      │             │        final_agent        │
                      │             │ (Polishes / Revises Plan) │
                      │             └─────────────┬─────────────┘
                      │                           │
                      └───────────────────────────┼───────────────────────────► END
```

### Shared State (`TravelState`)
- `messages`: Accumulated LangChain conversation messages (`Annotated[list[AnyMessage], operator.add]`)
- `user_query`: Original user travel prompt
- `guardrail_allowed` / `guardrail_reason`: Input guardrail decision and explanation
- `selected_agents`: Ordered list of specialist agents chosen by the supervisor
- `trip_constraints`: Extracted dictionary (`destination`, `origin`, `duration`, `budget`, `travel_style`, `special_preferences`)
- `supervisor_reasoning`: Routing rationale from `supervisor_agent`
- `flight_results`, `hotel_results`, `weather_results`, `budget_results`: Specialist outputs
- `itinerary` / `approval_request`: Draft itinerary and prompt for human review
- `approved` / `human_feedback`: HITL decision and revision notes
- `final_response`: Final 7-section travel guide generated by `final_agent`
- `llm_calls`: LLM call counter across the run

### Final Output Structure (`final_agent`)
1. **Trip Summary**
2. **Flight Information**
3. **Hotel Suggestions**
4. **Weather Information**
5. **Day-by-Day Itinerary**
6. **Estimated Budget**
7. **Final Recommendations**

---

## 5. 🔌 MCP Servers & Tools

Configured in [`mcp_client.py`](./mcp_client.py) using `MultiServerMCPClient`:

| Server | Transport | Command / URL | Tools Used |
| :--- | :--- | :--- | :--- |
| `tavily` | `streamable_http` | `https://mcp.tavily.com/mcp/?tavilyApiKey=...` | `tavily_search` |
| `aviationstack` | `stdio` | `uvx aviationstack-mcp` | `list_airports`, `list_airlines` |
| `weather` | `stdio` | `python custom_weather_mcp_server.py` (`FastMCP`) | `get_current_weather`, `get_forecast` |

### Custom Weather MCP Server ([`custom_weather_mcp_server.py`](./custom_weather_mcp_server.py))
Built with `mcp.server.fastmcp.FastMCP("Weather MCP Server")`, exposing:
- `get_current_weather(city: str)`: Queries OpenWeatherMap `/data/2.5/weather` (`units="metric"`) and returns temperature, feels-like temperature, humidity, condition description, and wind speed.
- `get_forecast(city: str)`: Queries OpenWeatherMap `/data/2.5/forecast` (`units="metric"`) and returns the next 5 forecast intervals with timestamp, temperature, and weather description.

---

## 6. 🧰 Tech Stack Breakdown

| Category | Technology / Package | Role in TripMate AI |
| :--- | :--- | :--- |
| **Agent Orchestration** | **LangGraph** (`StateGraph`, `interrupt`, `Command`) | Builds the conditional agent graph, manages state reducers, and pauses/resumes HITL execution. |
| **LLM Framework & Model** | **LangChain Core**, **LangChain Groq** (`ChatGroq` with `openai/gpt-oss-20b`) | Powers guardrails, supervisor routing, constraint extraction, specialist synthesis, budget analysis, itinerary drafting, and final polishing. |
| **MCP Layer** | **MCP Python SDK** (`FastMCP`), **`langchain-mcp-adapters`** (`MultiServerMCPClient`), **`uv` / `uvx`** | Exposes custom weather tools (`get_current_weather`, `get_forecast`) and bridges Tavily HTTP + AviationStack stdio MCP tools into LangChain. |
| **External Data APIs** | **OpenWeather API**, **AviationStack API**, **Tavily API** | Supplies live weather/forecasts, airport/airline reference data, and web search results for accommodations and travel context. |
| **Backend & Serving** | **FastAPI**, **Uvicorn**, **Jinja2**, **Pydantic**, **python-dotenv**, **certifi**, **nest_asyncio** | Serves the web UI and REST/JSON endpoints (`/api/travel`, `/api/travel/approve`, `/health`), with SSL bundle configuration. |
| **Persistence** | **PostgreSQL**, **`psycopg`**, **`psycopg_pool`**, **`langgraph-checkpoint-postgres`** | Persists graph checkpoints and interrupted thread state inside the `part3_hitl` schema. |
| **Frontend & Packaging** | **HTML5**, **CSS3**, **JavaScript**, **`marked.js`**, **`html2pdf.js`**, **Docker** | Renders the planner interface, Markdown output, and PDF export, and packages the app for container deployment. |

---

## 7. 📁 Project Structure & API Endpoints

### Folder Structure

```text
TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp--Supervisor-HITL-Guardrails/
├── app.py                         # FastAPI server, /api/travel, /api/travel/approve, /health
├── backend.py                     # LangGraph StateGraph, Supervisor, Guardrail, HITL & PostgresSaver
├── mcp_client.py                  # MultiServerMCPClient setup, lazy tool initializers & destination extractor
├── custom_weather_mcp_server.py   # Local FastMCP stdio server for OpenWeatherMap
├── templates/
│   └── index.html                 # Web UI template
├── static/
│   ├── script.js                  # Frontend API calls, thread ID storage, Markdown & PDF export
│   └── style.css                  # Application styling
├── requirements.txt               # Pinned Python dependencies
├── demo (2).excalidraw            # Architecture diagram (Excalidraw)
├── Dockerfile                     # Container build configuration (port 8000)
├── .dockerignore
├── .gitignore
├── LICENSE                        # MIT License
└── README.md
```

### API Endpoints (`app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the TripMate AI web interface (`templates/index.html`). |
| `POST` | `/api/travel` | Starts a travel-planning run (`{"message": "...", "thread_id": "..."}`). Returns `thread_id`, `answer` (draft itinerary when paused), `requires_approval`, `approval_request`, specialist outputs, supervisor metadata, and `llm_calls`. |
| `POST` | `/api/travel/approve` | Resumes a paused HITL thread (`{"thread_id": "...", "approved": true\|false, "feedback": "..."}`). Requires non-empty `feedback` when `approved` is `false`. |
| `GET` | `/health` | Health check returning status and active features (`supervisor_agent`, `input_guardrail`, `human_in_the_loop`). |

### Example HITL API Flow

1. **Start planning** (`POST /api/travel`):
```json
{
  "message": "Plan a 5-day trip to Tokyo from Dhaka under $1500."
}
```
When paused at `human_approval`, the response includes `"requires_approval": true`, `"thread_id": "hitl-..."`, and the draft itinerary in `"answer"` / `"itinerary"`.

2. **Approve or request revisions** (`POST /api/travel/approve`):
```json
{
  "thread_id": "hitl-...",
  "approved": false,
  "feedback": "Swap day 3 for a day trip to Nikko and prefer budget capsule hotels."
}
```
The graph resumes from the PostgreSQL checkpoint and returns the final 7-section plan.

---

## 8. 🚀 Getting Started & Setup

### Prerequisites
- Python 3.11+
- PostgreSQL database (local or hosted, e.g., Render / Neon / Supabase)
- [`uv`](https://docs.astral.sh/uv/) installed and available on `PATH` (used for `uvx aviationstack-mcp`)

### 1. Clone the Repository

```bash
git clone https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp--Supervisor-HITL-Guardrails.git
cd TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp--Supervisor-HITL-Guardrails
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (`.env`)

Create a `.env` file in the project root (ignored by Git via `.gitignore`):

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=postgresql://user:password@host:5432/dbname?sslmode=require
```

Optional LangSmith tracing variables:
```env
LANGSMITH_TRACING_V2=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=tripmate-ai
```

> **Notes**:
> - `backend.py` automatically appends `sslmode=require` to `DATABASE_URL` if not already present.
> - `mcp_client.py` reads `AVIATIONSTACK_API_KEY` from `.env` and forwards it to `aviationstack-mcp` as `AVIATION_STACK_API_KEY`.

### 4. Initialize the `part3_hitl` PostgreSQL Schema

Run once in pgAdmin Query Tool or `psql` against your target PostgreSQL database:
```sql
CREATE SCHEMA IF NOT EXISTS part3_hitl;
```
`backend.py` sets `options="-c search_path=part3_hitl,public"` and calls `checkpointer.setup()` to initialize the checkpoint tables within that schema.

### 5. Run the Application

```bash
python app.py
```

Or run Uvicorn directly:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser, explore the Swagger docs at `http://127.0.0.1:8000/docs`, or visit the live deployment at [https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com](https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com).

---

## 9. 🐳 Run with Docker

Build the Docker image:
```bash
docker build -t tripmate-ai .
```

Run the container with your `.env` file:
```bash
docker run -p 8000:8000 --env-file .env tripmate-ai
```

> **Note**: If you need `aviationstack-mcp` inside Docker, ensure `uv` / `uvx` is installed in the container image.

---

## 10. 🧪 Testing & Deployment Notes

* **Live Deployment:** [https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com](https://tripmate-ai-a-multi-agent-travel-planner-g65z.onrender.com)
* **HITL Revision Flow:** Submit a multi-aspect trip prompt via `POST /api/travel` (e.g., 6 days in Tokyo with flights, hotels, weather, and budget), inspect the paused draft itinerary (`requires_approval: true`), then call `POST /api/travel/approve` with `approved: false` and revision `feedback` (such as adding specific neighborhoods or dietary preferences) to verify `final_agent` applies the changes.
* **Selective Routing & Direct Approval:** Submit a narrower prompt (e.g., 4 days in Dubai with flights and hotels), confirm `selected_agents` only includes the needed specialists, and resume with `approved: true` to finalize.
* **Guardrail Enforcement:** Test with an off-topic coding prompt or a harmful/unsafe request to confirm `guardrail_blocked` stops execution early with `guardrail_allowed: false`.
* **Cloud Deployment:** `mcp_client.py` includes dynamic path fallback (`Path(__file__).resolve().parent` and `sys.executable`) so `stdio` MCP servers spawn reliably across local Windows environments and Linux containers.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.
