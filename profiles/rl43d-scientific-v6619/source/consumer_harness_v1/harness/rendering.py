"""Consumer rendering derived from the original RL43D V5 renderer.

Only the document and bundled pinned Three.js core are served. External HTTP
requests and WebSocket connections are blocked; browser OS sandboxing is not
claimed. The model and all credentials remain outside the document server.

No heuristic grades on judge failure. Browser contexts and documents are isolated.
Heavy runtime dependencies are imported only inside methods.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from .contracts import extract_complete_html, THREE_SHA256
import asyncio
import hashlib
import inspect
import json
import math
import re
import threading
import time
import traceback
import uuid

THREE_MODULE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
GLOBAL_AXES = ("geometry_complexity", "prompt_adherence", "lighting_and_materials", "spatial_coherence", "animation_and_interactivity")
RENDERER_VERSION = "rl43d-consumer-offline-webgl-v1"



def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def _hash(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value))[:100] or "run"


def _exception(exc):
    return {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}


WEBGL_CANARY = """<!doctype html><html><body style="margin:0"><canvas id="c" width="640" height="480"></canvas><script>
const g=document.getElementById('c').getContext('webgl',{preserveDrawingBuffer:true});if(!g)throw Error('No WebGL');
function s(k,t){let x=g.createShader(k);g.shaderSource(x,t);g.compileShader(x);if(!g.getShaderParameter(x,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(x));return x;}
let p=g.createProgram();g.attachShader(p,s(g.VERTEX_SHADER,'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}'));
g.attachShader(p,s(g.FRAGMENT_SHADER,'precision mediump float;void main(){gl_FragColor=vec4(.1,.9,.5,1.);}'));
g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error(g.getProgramInfoLog(p));g.useProgram(p);
g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ARRAY_BUFFER,new Float32Array([-.8,-.7,.8,-.7,0.,.8]),g.STATIC_DRAW);
let a=g.getAttribLocation(p,'a');g.enableVertexAttribArray(a);g.vertexAttribPointer(a,2,g.FLOAT,false,0,0);
g.clearColor(.06,.08,.25,1);g.clear(g.COLOR_BUFFER_BIT);g.drawArrays(g.TRIANGLES,0,3);
if(g.getError()!==g.NO_ERROR)throw Error('WebGL draw failed');</script></body></html>"""


def three_dependency_canary(module_url=THREE_MODULE_URL):
    return """<!doctype html><html><body style="margin:0"><script type="module">
import * as THREE from %s;
const scene=new THREE.Scene();scene.background=new THREE.Color(0x142039);
const camera=new THREE.PerspectiveCamera(55,640/480,.1,100);camera.position.set(3,2,4);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(640,480);document.body.appendChild(renderer.domElement);
scene.add(new THREE.Mesh(new THREE.BoxGeometry(1.5,1.5,1.5),new THREE.MeshNormalMaterial()));renderer.render(scene,camera);
</script></body></html>""" % json.dumps(module_url)


class _MemoryDocumentServer:
    """Serve only the supplied document; never map URLs to filesystem paths."""
    def __init__(self, html):
        self.body = html.encode("utf-8")
        self.document_path = "/scene/" + uuid.uuid4().hex
        self.server = self.thread = None

    def start(self):
        body, document_path = self.body, self.document_path
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                if path != document_path:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=.05), daemon=True)
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.url = self.origin + self.document_path
        return self.url

    def close(self):
        if self.server is not None:
            if self.thread is not None and self.thread.is_alive():
                self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=2)


@dataclass
class RenderOutcome:
    status: str
    success: bool
    reason: str
    html_path: str
    frame_paths: list = field(default_factory=list)
    console_errors: list = field(default_factory=list)
    page_errors: list = field(default_factory=list)
    network_errors: list = field(default_factory=list)
    blocked_requests: list = field(default_factory=list)
    canvas_count: int = 0
    webgl_canvas_count: int = 0
    view_actions: list = field(default_factory=list)
    elapsed_seconds: float = 0.0
    renderer_fingerprint: str = ""
    exception: dict = field(default_factory=dict)
    cleanup_errors: list = field(default_factory=list)
    dependency_requests: list = field(default_factory=list)
    phase: str = "input_validation"
    failure_scope: str = "none"
    failure_category: str = "none"
    retryable: bool = False
    browser_events: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def classify_render_outcome(result, phase):
    """Classify evidence; a single scene does not establish a global outage."""
    result.phase = phase
    transport = [e for e in result.network_errors if e.get("kind") == "transport" and e.get("url") not in result.blocked_requests]
    http = [e for e in result.network_errors if e.get("kind") == "http"]
    missing = [e for e in http if e.get("status") in {404, 410}]
    unavailable = [e for e in http if e.get("status") not in {404, 410}]
    def outcome(status, reason, scope, category, retryable=False, success=False):
        result.status, result.reason, result.success = status, reason, success
        result.failure_scope, result.failure_category, result.retryable = scope, category, retryable
        return result
    if result.exception and phase in {"setup", "start_http", "launch", "new_context", "new_page"}:
        return outcome("infrastructure_error", "renderer_startup_failed", "environment", "browser_or_runtime_startup", True)
    if result.browser_events:
        return outcome("infrastructure_error", "browser_or_page_terminated", "environment_or_document", "browser_termination", True)
    if transport:
        return outcome("render_unknown", "dependency_transport_failure", "dependency", "network_transport", True)
    if unavailable:
        return outcome("render_unknown", "dependency_service_or_access_failure", "dependency", "http_service_or_access", True)
    if result.blocked_requests or missing:
        return outcome("program_error", "blocked_or_missing_dependency", "document", "dependency_contract")
    if result.console_errors:
        return outcome("program_error", "javascript_console_error", "document", "javascript_console")
    if result.page_errors:
        return outcome("program_error", "javascript_exception", "document", "javascript")
    if result.exception:
        return outcome("render_unknown", "document_render_exception_"+phase, "document_or_environment", "render_timeout_or_exception", True)
    if result.frame_paths and result.webgl_canvas_count:
        return outcome("ok", "webgl_canvas_captured", "none", "none", success=True)
    return outcome("program_error", "no_webgl_frame", "document", "no_webgl_frame")


def viewport_canvas_clip(box, width, height):
    """Intersect an observed canvas box with its viewport; never wait for stability."""
    if not isinstance(box, dict): raise ValueError("Canvas has no visible bounding box.")
    values = {key: float(box[key]) for key in ("x", "y", "width", "height")}
    if not all(math.isfinite(value) for value in values.values()): raise ValueError("Canvas box is not finite.")
    x, y = max(0., values["x"]), max(0., values["y"])
    right, bottom = min(float(width), values["x"]+values["width"]), min(float(height), values["y"]+values["height"])
    if right-x < 1 or bottom-y < 1: raise ValueError("Canvas does not intersect the visible viewport.")
    return {"x": x, "y": y, "width": right-x, "height": bottom-y}


class ThreeJSRenderer:
    def __init__(self, output_dir, dependency_url=THREE_MODULE_URL, width=640, height=480,
                 settle_ms=1200, navigation_timeout_ms=20000, canvas_timeout_ms=10000,
                 total_timeout_seconds=40, frame_count=3,
                 allowed_hosts=("cdn.jsdelivr.net", "cdnjs.cloudflare.com", "unpkg.com"),
                 capture_timeout_ms=10000, preflight_attempts=2, dependency_bytes=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if dependency_bytes is None:
            raise ValueError("The bundled verified Three.js module is required; no network fallback exists.")
        self.dependency_bytes=dependency_bytes
        dependency_digest=None
        if dependency_bytes is not None:
            if not isinstance(dependency_bytes,bytes) or hashlib.sha256(dependency_bytes).hexdigest()!=THREE_SHA256:
                raise ValueError("Cached Three.js bytes differ from the pinned 0.160.0 core module.")
            dependency_digest=THREE_SHA256
        if urlsplit(dependency_url).scheme != "https" or urlsplit(dependency_url).hostname not in allowed_hosts:
            raise ValueError("Three.js dependency must use HTTPS on an explicitly allowed CDN host.")
        self.config = dict(version=RENDERER_VERSION, dependency_url=dependency_url, width=width, height=height,
                           settle_ms=settle_ms, navigation_timeout_ms=navigation_timeout_ms,
                           canvas_timeout_ms=canvas_timeout_ms, total_timeout_seconds=total_timeout_seconds,
                           frame_count=max(1, min(3, int(frame_count))), allowed_hosts=list(allowed_hosts),
                           capture_timeout_ms=int(capture_timeout_ms), preflight_attempts=max(1,min(3,int(preflight_attempts))),
                           classification="observed_program_error_vs_unknown_document_dependency_vs_runtime_failure",
                           capture_method="page_screenshot_visible_canvas_clip_without_locator_stability_wait",
                           cleanup_deadline_separate=True,dependency_sha256=dependency_digest,
                           dependency_transport="verified_local_bytes_at_original_url" if dependency_bytes is not None else "direct_browser_https")
        self.fingerprint = _hash(self.config)
        self.preflight_result = None

    async def preflight(self):
        attempts = {"webgl":[],"three_module":[]}
        async def probe(name, html):
            result = None
            for index in range(self.config["preflight_attempts"]):
                result = await self.render(html, run_id=f"canary_{name}_{index+1}")
                attempts[name].append(result.to_dict())
                if result.success or not result.retryable: break
            return result
        webgl = await probe("webgl", WEBGL_CANARY)
        dependency = await probe("three_module", three_dependency_canary(self.config["dependency_url"])) if webgl.success else None
        self.preflight_result = {"valid": bool(webgl.success and dependency and dependency.success),
                                 "webgl": webgl.to_dict(), "three_module": dependency.to_dict() if dependency else None,
                                 "renderer_fingerprint": self.fingerprint, "dependency_url": self.config["dependency_url"],
                                 "attempts":attempts,"checked_at_unix":time.time(),
                                 "health_evidence":"independent_known_good_canaries"}
        self.preflight_result["status"] = "ok" if self.preflight_result["valid"] else "infrastructure_error"
        _save_json(self.output_dir / "renderer_preflight.json", self.preflight_result)
        return self.preflight_result

    async def render(self, html, run_id=None):
        started = time.perf_counter()
        folder = self.output_dir / (_slug(run_id or "scene") + "_" + uuid.uuid4().hex[:10])
        folder.mkdir(parents=True, exist_ok=True)
        html_path = folder / "scene.html"
        html_path.write_text(str(html), encoding="utf-8")
        result = RenderOutcome("program_error", False, "uninitialized", str(html_path), renderer_fingerprint=self.fingerprint)
        if not extract_complete_html(html):
            result.reason = "missing_or_ambiguous_complete_html"
            result.failure_scope, result.failure_category = "document", "html_contract"
            _save_json(folder / "render.json", result.to_dict())
            return result
        server = _MemoryDocumentServer(html)
        browser = context = playwright = None
        cleanup_started = False
        phase = "setup"
        async def session():
            nonlocal browser, context, playwright, phase
            from playwright.async_api import async_playwright
            phase = "start_http"
            document_url = server.start()
            phase = "launch"
            playwright = await async_playwright().start()
            browser = await playwright.chromium.launch(headless=True, timeout=15000,
                args=["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage", "--no-sandbox"])
            browser.on("disconnected", lambda *args: result.browser_events.append({"event":"disconnected","phase":phase}) if not cleanup_started else None)
            phase = "new_context"
            context = await browser.new_context(viewport={"width": self.config["width"], "height": self.config["height"]},
                                                accept_downloads=False, service_workers="block", permissions=[])
            async def route_request(route):
                request = route.request
                u = urlsplit(request.url)
                if self.dependency_bytes is not None and request.url==self.config["dependency_url"] and not request.is_navigation_request():
                    await route.fulfill(status=200,content_type="application/javascript",headers={"Access-Control-Allow-Origin":"*"},body=self.dependency_bytes)
                    return
                local = request.url == document_url or request.url == server.origin + "/favicon.ico"
                if local:
                    await route.continue_()
                else:
                    result.blocked_requests.append(request.url)
                    await route.abort("blockedbyclient")
            await context.route("**/*", route_request)
            async def block_websocket(socket):
                result.blocked_requests.append(socket.url)
                await socket.close(code=1008, reason="Offline scene rendering")
            await context.route_web_socket("**/*", block_websocket)
            await context.add_init_script("""(() => {const original=HTMLCanvasElement.prototype.getContext;
              HTMLCanvasElement.prototype.getContext=function(kind,attributes){
                const isGL=['webgl','webgl2','experimental-webgl'].includes(kind);
                const ctx=original.call(this,kind,isGL?Object.assign({},attributes||{},{preserveDrawingBuffer:true}):attributes);
                if(isGL&&ctx)this.setAttribute('data-rl43d-webgl','1');return ctx;};})();""")
            phase = "new_page"
            page = await context.new_page()
            page.on("crash", lambda *args: result.browser_events.append({"event":"page_crash","phase":phase}) if not cleanup_started else None)
            page.on("pageerror", lambda err: result.page_errors.append(str(err)) if not cleanup_started else None)
            page.on("request", lambda req: result.dependency_requests.append(req.url) if urlsplit(req.url).hostname in self.config["allowed_hosts"] else None)
            page.on("console", lambda msg: result.console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("requestfailed", lambda req: result.network_errors.append({"kind": "transport", "url": req.url, "error": req.failure}) if not cleanup_started else None)
            page.on("response", lambda response: result.network_errors.append({"kind": "http", "url": response.url, "status": response.status}) if not cleanup_started and response.status >= 400 else None)
            phase = "navigate"
            await page.goto(document_url, wait_until="domcontentloaded", timeout=self.config["navigation_timeout_ms"])
            phase = "wait_canvas"
            await page.wait_for_function("() => [...document.querySelectorAll('canvas[data-rl43d-webgl]')].some(c => c.width>1&&c.height>1&&c.getBoundingClientRect().width>1&&c.getBoundingClientRect().height>1)", timeout=self.config["canvas_timeout_ms"])
            phase = "settle"
            await page.wait_for_timeout(self.config["settle_ms"])
            result.canvas_count = await page.locator("canvas").count()
            canvases = page.locator("canvas[data-rl43d-webgl]")
            result.webgl_canvas_count = await canvases.count()
            boxes = [await canvases.nth(i).bounding_box() for i in range(result.webgl_canvas_count)]
            best = max(range(len(boxes)), key=lambda i: (boxes[i] or {}).get("width", 0) * (boxes[i] or {}).get("height", 0))
            canvas, box = canvases.nth(best), boxes[best]
            phase = "capture"
            for view in range(self.config["frame_count"]):
                if view and box:
                    x, y = box["x"] + box["width"] * .5, box["y"] + box["height"] * .5
                    await page.mouse.move(x, y)
                    await page.mouse.down()
                    await page.mouse.move(x + (100 if view == 1 else -100), y - 45, steps=10)
                    await page.mouse.up()
                    if view == 2:
                        await page.mouse.wheel(0, -120)
                    await page.wait_for_timeout(350)
                path = folder / f"canvas_{view + 1}.png"
                box = await canvas.bounding_box()
                clip = viewport_canvas_clip(box, self.config["width"], self.config["height"])
                await page.screenshot(path=str(path), clip=clip, full_page=False,
                                      animations="allow", caret="hide", scale="css",
                                      timeout=self.config["capture_timeout_ms"])
                result.frame_paths.append(str(path))
                result.view_actions.append("initial_canvas" if not view else ("pointer_drag" if view == 1 else "pointer_drag_and_wheel"))
            phase = "complete"
        try:
            await asyncio.wait_for(session(), timeout=self.config["total_timeout_seconds"])
        except Exception as exc:
            result.exception = _exception(exc)
        finally:
            # Cleanup has a separate bounded allowance. A completed capture is
            # not invalidated merely because Chromium takes time to close.
            cleanup_started = True
            for resource, method in ((context, "close"), (browser, "close"), (playwright, "stop")):
                if resource is not None:
                    try:
                        await asyncio.wait_for(getattr(resource, method)(), timeout=5)
                    except Exception as exc:
                        result.cleanup_errors.append(f"{method}: {type(exc).__name__}: {exc}")
            try:
                # Only the local memory server is stopped here (50ms poll period).
                # Avoid a second executor/thread pool merely for this short cleanup.
                server.close()
            except Exception as exc:
                result.cleanup_errors.append(str(exc))
        classify_render_outcome(result,phase)
        result.elapsed_seconds = time.perf_counter() - started
        _save_json(folder / "render.json", result.to_dict())
        return result


