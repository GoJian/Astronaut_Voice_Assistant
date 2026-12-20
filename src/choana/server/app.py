"""Choana gateway: one HTTP surface for every client (web UI now, native apps later).

Routes:
  GET   /                 the web UI (static files from web/dist)
  POST  /api/offer        WebRTC offer -> answer; starts a voice session
                          body: {sdp, type, pc_id?, restart_pc?, requestData?: {voice?, greet?, reasoning?, asr?, llm?}}
  PATCH /api/offer        trickle ICE candidates for an existing peer connection
  GET   /api/status       health and round-trip time of the LLM, ASR and TTS services
  GET   /api/config       voices and defaults, for building client settings UIs
  GET   /api/health       crew-health snapshot for the panel (simulated data)
  POST  /api/health/scenario  {"scenario": str, "stage": "beginning"|"developing"|"full"} (or
                        "elapsed_min": float): switch the simulation
  GET   /api/health/history?kind=heart_rate&minutes=60   readings of one vital, oldest first
  POST  /api/health/measure  {"kind": "bp_sys"}: ask an on-demand device for a measurement
  POST  /api/health/clear    start a new simulated record; the old one is archived to a file

Media and conversation events then flow over WebRTC (audio + RTVI data channel);
see docs/interface.md for the message contract.

Security: there is no authentication. Bind to localhost (the default) and reach
it through an SSH tunnel, or through a private tailnet; never expose it publicly.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pydantic import BaseModel

from choana.config import VOICE_INFO, VOICES, Config
from choana.core.runtime import HealthRuntime
from choana.voice.bot import ASR_BACKENDS, LLM_BACKENDS, SessionOptions, run_pipeline

CFG = Config()
MAX_SESSIONS = int(os.environ.get("CHOANA_MAX_SESSIONS", "2"))
WEB_DIR = Path(os.environ.get("CHOANA_WEB_DIR", Path(__file__).resolve().parents[3] / "web" / "dist"))

webrtc = SmallWebRTCRequestHandler()
sessions: dict[str, dict] = {}  # session_id -> {"pc_id", "started", "voice"}
# One mission core for the gateway: every voice session and the panel share it.
health: HealthRuntime | None = HealthRuntime(CFG.health_scenario, db=CFG.health_db) if CFG.health else None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(f"Choana gateway: LLM {CFG.llm_url} | ASR {CFG.asr_url} | TTS {CFG.tts_url} | UI {WEB_DIR}")
    if health:
        health.start()
        logger.info(f"Mission core: crew health, scenario {health.scenario} (simulated)")
    yield
    if health:
        await health.stop()
    await webrtc.close()


app = FastAPI(title="Choana gateway", lifespan=lifespan)


async def _session(connection: SmallWebRTCConnection, session_id: str, options: SessionOptions) -> None:
    sessions[session_id] = {"pc_id": connection.pc_id, "started": time.time(), "voice": options.voice or CFG.voice, "reasoning": options.reasoning,
                           "asr": options.asr if options.asr in CFG.asr_backends() else "nemotron",
                           "llm": options.llm if options.llm in CFG.llm_endpoints() else "lightning"}
    try:
        transport = SmallWebRTCTransport(
            webrtc_connection=connection,
            params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        )
        await run_pipeline(transport, options=options, session_id=session_id, cfg=CFG, health=health)
    except Exception:
        logger.exception(f"[{session_id}] session failed")
    finally:
        sessions.pop(session_id, None)
        logger.info(f"[{session_id}] session ended ({len(sessions)} active)")


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks):
    is_new = not request.pc_id or all(s["pc_id"] != request.pc_id for s in sessions.values())
    if is_new and len(sessions) >= MAX_SESSIONS:
        raise HTTPException(status_code=429, detail=f"{MAX_SESSIONS} voice session(s) already active")
    options = SessionOptions.from_request(request.request_data)

    async def on_connection(connection: SmallWebRTCConnection):
        session_id = uuid.uuid4().hex[:8]
        background_tasks.add_task(_session, connection, session_id, options)

    return await webrtc.handle_web_request(request=request, webrtc_connection_callback=on_connection)


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    await webrtc.handle_patch_request(request)
    return {"status": "success"}


async def _probe(http: aiohttp.ClientSession, url: str) -> dict:
    t = time.perf_counter()
    try:
        async with http.get(url) as r:
            ok = r.status == 200
            await r.read()
        return {"ok": ok, "ms": round((time.perf_counter() - t) * 1000, 1), "url": url}
    except Exception as e:
        return {"ok": False, "ms": None, "url": url, "error": type(e).__name__}


@app.get("/api/status")
async def status():
    timeout = aiohttp.ClientTimeout(total=2)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        probes = [
            _probe(http, CFG.llm_url.rstrip("/") + "/models"),
            _probe(http, CFG.asr_health_url),
            _probe(http, CFG.tts_url.rstrip("/") + "/health"),
        ]
        names = ["llm", "asr", "tts"]
        if CFG.voxtral_url:
            probes.append(_probe(http, CFG.voxtral_health_url))
            names.append("asr_voxtral")
        for key, (url, _model) in CFG.llm_endpoints().items():
            if key != "lightning":
                probes.append(_probe(http, url.rstrip("/") + "/models"))
                names.append(f"llm_{key.replace('-', '_')}")
        services = dict(zip(names, await asyncio.gather(*probes), strict=True))
    return {
        "services": services,
        "sessions": {"active": len(sessions), "max": MAX_SESSIONS},
        "llm_model": CFG.llm_model,
    }


@app.get("/api/config")
async def config():
    return {"voices": VOICES, "voice_info": VOICE_INFO, "default_voice": CFG.voice, "llm_model": CFG.llm_model, "tts_engine": CFG.tts_engine,
            "default_reasoning": False,
            "asr_backends": {k: ASR_BACKENDS[k] for k in CFG.asr_backends()}, "default_asr": "nemotron",
            "llm_backends": {k: LLM_BACKENDS[k] for k in CFG.llm_endpoints()}, "default_llm": "lightning"}


class ScenarioRequest(BaseModel):
    scenario: str
    stage: str | None = None  # beginning | developing | full
    elapsed_min: float = 0


@app.get("/api/health")
async def health_snapshot():
    if not health:
        raise HTTPException(status_code=404, detail="mission core disabled (CHOANA_HEALTH=0)")
    return health.snapshot()


@app.post("/api/health/scenario")
async def health_scenario(req: ScenarioRequest):
    """Simulation control for demos and tests. It changes which synthetic data is generated;
    it cannot edit, delete, or acknowledge anything in the record."""
    if not health:
        raise HTTPException(status_code=404, detail="mission core disabled (CHOANA_HEALTH=0)")
    if not 0 <= req.elapsed_min <= 120:
        raise HTTPException(status_code=422, detail="elapsed_min must be 0 to 120")
    try:
        return health.set_scenario(req.scenario, req.elapsed_min, stage=req.stage)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e).strip('"')) from None


class MeasureRequest(BaseModel):
    kind: str


@app.get("/api/health/history")
async def health_history(kind: str, minutes: float = 60):
    if not health:
        raise HTTPException(status_code=404, detail="mission core disabled (CHOANA_HEALTH=0)")
    if not 1 <= minutes <= 24 * 60:
        raise HTTPException(status_code=422, detail="minutes must be 1 to 1440")
    try:
        return health.history(kind, minutes)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e).strip('"')) from None


@app.post("/api/health/measure")
async def health_measure(req: MeasureRequest):
    """Start an on-demand measurement (the simulated blood-pressure cuff). The result is stored
    like any reading and read out in any open voice session."""
    if not health:
        raise HTTPException(status_code=404, detail="mission core disabled (CHOANA_HEALTH=0)")
    try:
        return health.request_measurement(req.kind)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e).strip('"')) from None


@app.post("/api/health/clear")
async def health_clear():
    """Operator action from the panel: archive the current record and start a new one. No
    model-facing tool can do this."""
    if not health:
        raise HTTPException(status_code=404, detail="mission core disabled (CHOANA_HEALTH=0)")
    return health.clear_record()


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:

    @app.get("/", response_class=HTMLResponse)
    async def no_ui():
        return (
            "<h1>Choana gateway</h1><p>The web UI is not built. On a machine with Node.js run "
            "<code>scripts/build_web.sh</code>, then restart the gateway.</p>"
        )
