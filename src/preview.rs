//! Pure-Rust local HTTP + RFC 6455 WebSocket live preview server.

use crate::engine::GpuEngine;
use crate::timeline::FilmSpec;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

const WS_MAGIC_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_WS_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_HTTP_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS: usize = 64;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_ACTIVE_CONNECTIONS: usize = 64;
const PARTIAL_READ_DEADLINE_SECS: u64 = 10;

#[derive(Debug, Clone)]
pub struct PreviewServerConfig {
    pub host: String,
    pub port: u16,
    pub film_path: PathBuf,
    pub force_fallback: bool,
}

pub struct PreviewServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl PreviewServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Nudge the listener out of blocking/polling if needed.
        let connect_ip = if self.addr.ip().is_unspecified() {
            "127.0.0.1".to_string()
        } else {
            self.addr.ip().to_string()
        };
        let _ = TcpStream::connect_timeout(
            &format!("{}:{}", connect_ip, self.addr.port())
                .parse()
                .unwrap_or(self.addr),
            Duration::from_millis(100),
        );
    }

    pub fn join(mut self) {
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PreviewServerHandle {
    fn drop(&mut self) {
        self.shutdown();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

struct PreviewState {
    film_path: PathBuf,
    force_fallback: bool,
    last_mtime: Option<SystemTime>,
    spec: FilmSpec,
    engine: GpuEngine,
}

impl PreviewState {
    fn new(config: &PreviewServerConfig) -> Result<Self, String> {
        let spec = FilmSpec::load(&config.film_path)?;
        let last_mtime = file_mtime(&config.film_path);
        let engine = GpuEngine::new_with_options(spec.width, spec.height, config.force_fallback)?;
        Ok(Self {
            film_path: config.film_path.clone(),
            force_fallback: config.force_fallback,
            last_mtime,
            spec,
            engine,
        })
    }

    fn reload_if_changed(&mut self) -> Result<(), String> {
        let cur_mtime = file_mtime(&self.film_path);
        if cur_mtime.is_some() && cur_mtime == self.last_mtime {
            return Ok(());
        }
        let new_spec = FilmSpec::load(&self.film_path)?;
        if new_spec.width != self.spec.width || new_spec.height != self.spec.height {
            self.engine =
                GpuEngine::new_with_options(new_spec.width, new_spec.height, self.force_fallback)?;
        }
        self.spec = new_spec;
        self.last_mtime = cur_mtime;
        Ok(())
    }

    fn render_png_with_overrides(
        &mut self,
        frame_idx: u32,
        overrides: &[(String, f32)],
    ) -> Result<(Vec<u8>, f64), String> {
        self.reload_if_changed()?;
        let mut effective = self.spec.clone();
        effective.apply_overrides(overrides);
        let t0 = Instant::now();
        let rgba = self.engine.render_frame_rgba_checked(&effective, frame_idx)?;
        let png_bytes =
            GpuEngine::encode_rgba_to_png_bytes(&rgba, self.engine.width(), self.engine.height())?;
        Ok((png_bytes, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn spec_json(&mut self) -> Result<Value, String> {
        self.reload_if_changed()?;
        let scenes: Vec<Value> = self
            .spec
            .scenes
            .iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "duration": s.duration,
                    "shader": s.shader,
                    "accent": s.accent,
                    "params": s.params,
                })
            })
            .collect();
        Ok(json!({
            "title": self.spec.title,
            "width": self.spec.width,
            "height": self.spec.height,
            "fps": self.spec.fps,
            "total_frames": self.spec.total_frames(),
            "duration_sec": self.spec.total_duration(),
            "crt_strength": self.spec.crt_strength,
            "params": self.spec.params,
            "scenes": scenes,
            "gpu": self.engine.gpu_name(),
        }))
    }
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

pub fn start_preview_server(config: PreviewServerConfig) -> Result<PreviewServerHandle, String> {
    let state = Arc::new(Mutex::new(PreviewState::new(&config)?));
    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind preview server on {bind_addr}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to query bound preview address: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to configure non-blocking listener: {e}"))?;

    let display_host = if local_addr.ip().is_unspecified() {
        "127.0.0.1".to_string()
    } else {
        local_addr.ip().to_string()
    };

    println!("Listening on http://{}:{}", display_host, local_addr.port());
    println!("WebSocket ws://{}:{}/ws", display_host, local_addr.port());
    let _ = io::stdout().flush();

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown);
    let active_conns = Arc::new(AtomicUsize::new(0));

    let join_handle = thread::spawn(move || {
        while !shutdown_flag.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    let prev = active_conns.fetch_add(1, Ordering::SeqCst);
                    if prev >= MAX_ACTIVE_CONNECTIONS {
                        active_conns.fetch_sub(1, Ordering::SeqCst);
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        let _ = write_json_response(
                            &mut stream,
                            "503 Service Unavailable",
                            &json!({ "error": "Too many concurrent preview connections" }),
                        );
                        continue;
                    }
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
                    let st = Arc::clone(&state);
                    let sd = Arc::clone(&shutdown_flag);
                    let counter = Arc::clone(&active_conns);
                    thread::spawn(move || {
                        struct ConnGuard(Arc<AtomicUsize>);
                        impl Drop for ConnGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        let _guard = ConnGuard(counter);
                        handle_connection(stream, st, sd);
                    });
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15));
                }
                Err(_) => {
                    if shutdown_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
    });

    Ok(PreviewServerHandle {
        addr: local_addr,
        shutdown,
        join_handle: Some(join_handle),
    })
}

pub fn run_preview_server(config: PreviewServerConfig) -> Result<(), String> {
    let handle = start_preview_server(config)?;
    handle.join();
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP/1.1 & WebSocket Connection Handling
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    headers: HashMap<String, String>,
}

fn read_bounded_http_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    loop {
        let avail = reader
            .fill_buf()
            .map_err(|e| format!("HTTP read error: {e}"))?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            if buf.len() + nl + 1 > max_bytes {
                return Err(format!("HTTP line exceeds {max_bytes} bytes"));
            }
            buf.extend_from_slice(&avail[..=nl]);
            reader.consume(nl + 1);
            break;
        } else {
            let len = avail.len();
            if buf.len() + len > max_bytes {
                return Err(format!("HTTP line exceeds {max_bytes} bytes"));
            }
            buf.extend_from_slice(avail);
            reader.consume(len);
        }
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| "Invalid UTF-8 in HTTP request".to_string())
}

fn read_http_request(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, String> {
    let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(10)));

    let request_line = match read_bounded_http_line(reader, MAX_HTTP_LINE_BYTES)? {
        Some(line) => line,
        None => return Ok(None),
    };

    let parts: Vec<&str> = request_line
        .trim_end_matches(&['\r', '\n'][..])
        .split_whitespace()
        .collect();
    if parts.len() < 2 {
        return Err("Malformed HTTP request line".to_string());
    }
    let method = parts[0].to_ascii_uppercase();
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut header_count = 0usize;
    let mut total_bytes = request_line.len();
    while let Some(line) = read_bounded_http_line(reader, MAX_HTTP_LINE_BYTES)? {
        total_bytes += line.len();
        if total_bytes > MAX_HTTP_HEADER_BYTES {
            return Err("HTTP headers exceed maximum allowed size".to_string());
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            return Err("Too many HTTP headers".to_string());
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            headers
                .entry(key)
                .and_modify(|existing| {
                    existing.push_str(", ");
                    existing.push_str(val);
                })
                .or_insert_with(|| val.to_string());
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
    }))
}

fn is_allowed_local_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
        return false;
    }
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or("");
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(after) = host_port.strip_prefix('[') {
        after.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn handle_connection(
    stream: TcpStream,
    state: Arc<Mutex<PreviewState>>,
    shutdown: Arc<AtomicBool>,
) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);

    let req = match read_http_request(&mut reader) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            let status = if e.contains("exceed") || e.contains("Too many") {
                "431 Request Header Fields Too Large"
            } else {
                "400 Bad Request"
            };
            let _ = write_json_response(&mut writer, status, &json!({ "error": e }));
            return;
        }
    };

    if let Some(origin) = req.headers.get("origin") {
        if !is_allowed_local_origin(origin) {
            let _ = write_json_response(
                &mut writer,
                "403 Forbidden",
                &json!({ "error": "Cross-site origin rejected by local preview server" }),
            );
            return;
        }
    }

    if req.method != "GET" {
        let _ = write_json_response(
            &mut writer,
            "405 Method Not Allowed",
            &json!({ "error": "Only GET is supported" }),
        );
        return;
    }

    if req.path == "/ws" {
        if let Err(e) = upgrade_and_run_ws(reader, writer, &req, state, shutdown) {
            eprintln!("[preview ws] {e}");
        }
        return;
    }

    let mut stream = writer;

    if req.path == "/" || req.path == "/index.html" {
        let html = build_preview_html();
        let _ = write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", html.as_bytes());
        return;
    }

    if req.path == "/api/spec" {
        let res = {
            let mut guard = match state.lock() {
                Ok(g) => g,
                Err(_) => {
                    let _ = write_json_response(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({ "error": "Preview state lock poisoned" }),
                    );
                    return;
                }
            };
            guard.spec_json()
        };
        match res {
            Ok(val) => {
                let _ = write_json_response(&mut stream, "200 OK", &val);
            }
            Err(e) => {
                let _ = write_json_response(&mut stream, "500 Internal Server Error", &json!({ "error": e }));
            }
        }
        return;
    }

    if let Some(frame_str) = req.path.strip_prefix("/api/frame/") {
        let frame_idx: u32 = match frame_str.parse() {
            Ok(v) => v,
            Err(_) => {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({ "error": format!("Invalid frame index '{frame_str}'") }),
                );
                return;
            }
        };

        let overrides = match parse_query_overrides(&req.query) {
            Ok(ov) => ov,
            Err(e) => {
                let _ = write_json_response(&mut stream, "400 Bad Request", &json!({ "error": e }));
                return;
            }
        };

        let rendered = {
            let mut guard = match state.lock() {
                Ok(g) => g,
                Err(_) => {
                    let _ = write_json_response(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({ "error": "Preview state lock poisoned" }),
                    );
                    return;
                }
            };
            guard.render_png_with_overrides(frame_idx, &overrides)
        };

        match rendered {
            Ok((png_bytes, _ms)) => {
                let _ = write_http_response(&mut stream, "200 OK", "image/png", &png_bytes);
            }
            Err(e) => {
                let _ = write_json_response(&mut stream, "500 Internal Server Error", &json!({ "error": e }));
            }
        }
        return;
    }

    let _ = write_json_response(
        &mut stream,
        "404 Not Found",
        &json!({ "error": format!("Not found: {}", req.path) }),
    );
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) -> io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(stream, status, "application/json; charset=utf-8", &payload)
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn parse_query_overrides(query: &str) -> Result<Vec<(String, f32)>, String> {
    let mut out = Vec::new();
    if query.is_empty() {
        return Ok(out);
    }
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = pair
            .split_once('=')
            .ok_or_else(|| format!("Malformed query parameter '{pair}'"))?;
        let key = percent_decode(raw_k);
        let val_str = percent_decode(raw_v);
        if key == "_" || key == "t" {
            continue;
        }
        let param_name = key.strip_prefix("param.").unwrap_or(&key).to_string();
        let val: f32 = val_str
            .parse()
            .map_err(|_| format!("Invalid numeric override '{param_name}={val_str}'"))?;
        if !val.is_finite() {
            return Err(format!("Non-finite override for '{param_name}'"));
        }
        out.push((param_name, val));
    }
    Ok(out)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// RFC 6455 WebSocket Server
// ---------------------------------------------------------------------------

fn upgrade_and_run_ws(
    mut reader: BufReader<TcpStream>,
    mut stream: TcpStream,
    req: &HttpRequest,
    state: Arc<Mutex<PreviewState>>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), String> {
    let upgrade = req.headers.get("upgrade").map(|s| s.as_str()).unwrap_or("");
    let connection = req
        .headers
        .get("connection")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let ws_key = req.headers.get("sec-websocket-key");
    let ws_version = req
        .headers
        .get("sec-websocket-version")
        .map(|s| s.trim())
        .unwrap_or("");

    let has_upgrade_conn = connection
        .split(',')
        .any(|tok| tok.trim() == "upgrade");

    if !upgrade.eq_ignore_ascii_case("websocket")
        || !has_upgrade_conn
        || ws_key.is_none()
        || (!ws_version.is_empty() && ws_version != "13")
    {
        let _ = write_json_response(
            &mut stream,
            "400 Bad Request",
            &json!({ "error": "Invalid WebSocket upgrade headers" }),
        );
        return Err("Invalid WebSocket upgrade headers".to_string());
    }

    let accept = compute_ws_accept(ws_key.unwrap().trim());
    let handshake = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream
        .write_all(handshake.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("WebSocket handshake write error: {e}"))?;

    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(250)));

    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();

    while !shutdown.load(Ordering::SeqCst) {
        let frame = match read_ws_frame(&mut reader, &shutdown, true) {
            Ok(Some(f)) => f,
            Ok(None) => continue, // idle read timeout; re-check shutdown
            Err(WsReadError::Closed) => break,
            Err(WsReadError::Protocol(msg)) => {
                let _ = write_ws_frame(&mut stream, 0x8, &1002u16.to_be_bytes());
                let _ = stream.shutdown(Shutdown::Both);
                return Err(msg);
            }
        };

        match frame.opcode {
            0x8 => {
                // Close: echo close status code if present and shut down cleanly.
                let close_payload = if frame.payload.len() >= 2 {
                    &frame.payload[..2]
                } else {
                    &[][..]
                };
                let _ = write_ws_frame(&mut stream, 0x8, close_payload);
                let _ = stream.shutdown(Shutdown::Both);
                break;
            }
            0x9 => {
                // Ping -> Pong echoing exact payload.
                write_ws_frame(&mut stream, 0xA, &frame.payload)
                    .map_err(|e| format!("Failed sending WebSocket pong: {e}"))?;
            }
            0xA => {
                // Unsolicited Pong -> ignore.
            }
            0x0..=0x2 => {
                let opcode = if frame.opcode == 0x0 {
                    match frag_opcode {
                        Some(op) => op,
                        None => {
                            let _ = write_ws_frame(&mut stream, 0x8, &1002u16.to_be_bytes());
                            return Err("Unexpected WebSocket continuation frame".to_string());
                        }
                    }
                } else {
                    if frag_opcode.is_some() {
                        let _ = write_ws_frame(&mut stream, 0x8, &1002u16.to_be_bytes());
                        return Err("Interleaved non-control WebSocket frame".to_string());
                    }
                    frame.opcode
                };

                if frag_buf.len() + frame.payload.len() > MAX_WS_PAYLOAD_BYTES {
                    let _ = write_ws_frame(&mut stream, 0x8, &1009u16.to_be_bytes());
                    return Err("WebSocket message exceeds size limit".to_string());
                }
                frag_buf.extend_from_slice(&frame.payload);

                if !frame.fin {
                    frag_opcode = Some(opcode);
                    continue;
                }

                let full_msg = std::mem::take(&mut frag_buf);
                frag_opcode = None;

                if opcode == 0x1 {
                    let reply = handle_ws_text_message(&full_msg, &state);
                    write_ws_frame(&mut stream, 0x1, reply.as_bytes())
                        .map_err(|e| format!("Failed sending WebSocket text reply: {e}"))?;
                }
            }
            other => {
                let _ = write_ws_frame(&mut stream, 0x8, &1003u16.to_be_bytes());
                return Err(format!("Unsupported WebSocket opcode 0x{other:x}"));
            }
        }
    }

    Ok(())
}

fn handle_ws_text_message(payload: &[u8], state: &Arc<Mutex<PreviewState>>) -> String {
    let text = match std::str::from_utf8(payload) {
        Ok(s) => s,
        Err(_) => return json!({ "type": "error", "error": "Invalid UTF-8 payload" }).to_string(),
    };
    let msg: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            return json!({ "type": "error", "error": format!("Invalid JSON command: {e}") })
                .to_string()
        }
    };

    let msg_type = msg.get("type").and_then(|v| v.as_str()).unwrap_or("render");
    if msg_type == "ping" {
        return json!({ "type": "pong" }).to_string();
    }

    if msg_type != "render" {
        return json!({ "type": "error", "error": format!("Unknown command type '{msg_type}'") })
            .to_string();
    }

    let frame_idx = match msg.get("frame").and_then(|v| v.as_u64()) {
        Some(f) if f <= u32::MAX as u64 => f as u32,
        _ => {
            return json!({ "type": "error", "error": "Missing or invalid integer 'frame'" })
                .to_string()
        }
    };

    let mut overrides = Vec::new();
    if let Some(ov_val) = msg.get("overrides") {
        let Some(map) = ov_val.as_object() else {
            return json!({ "type": "error", "error": "'overrides' must be a JSON object" })
                .to_string();
        };
        for (k, v) in map {
            let Some(num) = v.as_f64() else {
                return json!({
                    "type": "error",
                    "error": format!("Override '{k}' must be a finite number")
                })
                .to_string();
            };
            let fv = num as f32;
            if !fv.is_finite() {
                return json!({
                    "type": "error",
                    "error": format!("Override '{k}' is non-finite")
                })
                .to_string();
            }
            overrides.push((k.clone(), fv));
        }
    }

    let rendered = {
        let mut guard = match state.lock() {
            Ok(g) => g,
            Err(_) => {
                return json!({ "type": "error", "error": "Preview state lock poisoned" })
                    .to_string()
            }
        };
        guard.render_png_with_overrides(frame_idx, &overrides)
    };

    match rendered {
        Ok((png_bytes, elapsed_ms)) => json!({
            "type": "frame",
            "frame": frame_idx,
            "elapsed_ms": elapsed_ms,
            "png_base64": base64_encode(&png_bytes),
        })
        .to_string(),
        Err(e) => json!({ "type": "error", "error": e }).to_string(),
    }
}

pub struct WsFrame {
    pub fin: bool,
    pub opcode: u8,
    pub payload: Vec<u8>,
}

#[derive(Debug)]
enum WsReadError {
    Closed,
    Protocol(String),
}

fn read_exact_with_deadline(
    reader: &mut BufReader<TcpStream>,
    buf: &mut [u8],
    shutdown: &AtomicBool,
    allow_idle_return: bool,
) -> Result<bool, WsReadError> {
    let mut offset = 0usize;
    let deadline = Instant::now() + Duration::from_secs(PARTIAL_READ_DEADLINE_SECS);
    while offset < buf.len() {
        if shutdown.load(Ordering::SeqCst) {
            return Err(WsReadError::Closed);
        }
        match reader.read(&mut buf[offset..]) {
            Ok(0) => return Err(WsReadError::Closed),
            Ok(n) => offset += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if allow_idle_return && offset == 0 {
                    return Ok(false);
                }
                if Instant::now() >= deadline {
                    return Err(WsReadError::Closed);
                }
            }
            Err(e) => return Err(WsReadError::Protocol(format!("WebSocket read error: {e}"))),
        }
    }
    Ok(true)
}

fn read_ws_frame(
    reader: &mut BufReader<TcpStream>,
    shutdown: &AtomicBool,
    require_mask: bool,
) -> Result<Option<WsFrame>, WsReadError> {
    let mut header = [0u8; 2];
    if !read_exact_with_deadline(reader, &mut header, shutdown, true)? {
        return Ok(None);
    }

    let fin = (header[0] & 0x80) != 0;
    let rsv = header[0] & 0x70;
    let opcode = header[0] & 0x0F;
    let masked = (header[1] & 0x80) != 0;
    let len_code = header[1] & 0x7F;

    if rsv != 0 {
        return Err(WsReadError::Protocol(
            "Non-zero WebSocket RSV bits without negotiated extensions".to_string(),
        ));
    }
    if require_mask && !masked {
        return Err(WsReadError::Protocol(
            "Client-to-server WebSocket frames must be masked (RFC 6455 §5.1)".to_string(),
        ));
    }

    let is_control = opcode >= 0x8;
    if is_control && !fin {
        return Err(WsReadError::Protocol(
            "Fragmented WebSocket control frames are forbidden (RFC 6455 §5.5)".to_string(),
        ));
    }

    let payload_len: usize = match len_code {
        0..=125 => len_code as usize,
        126 => {
            if is_control {
                return Err(WsReadError::Protocol(
                    "WebSocket control frame payload exceeds 125 bytes".to_string(),
                ));
            }
            let mut ext = [0u8; 2];
            read_exact_with_deadline(reader, &mut ext, shutdown, false)?;
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            if is_control {
                return Err(WsReadError::Protocol(
                    "WebSocket control frame payload exceeds 125 bytes".to_string(),
                ));
            }
            let mut ext = [0u8; 8];
            read_exact_with_deadline(reader, &mut ext, shutdown, false)?;
            let raw_len = u64::from_be_bytes(ext);
            if raw_len > MAX_WS_PAYLOAD_BYTES as u64 {
                return Err(WsReadError::Protocol(format!(
                    "WebSocket frame too large ({raw_len} bytes)"
                )));
            }
            raw_len as usize
        }
        _ => unreachable!(),
    };

    if payload_len > MAX_WS_PAYLOAD_BYTES {
        return Err(WsReadError::Protocol(format!(
            "WebSocket frame too large ({payload_len} bytes)"
        )));
    }
    if opcode == 0x8 && payload_len == 1 {
        return Err(WsReadError::Protocol(
            "Invalid 1-byte WebSocket Close payload (RFC 6455 §5.5.1)".to_string(),
        ));
    }

    let mask_key = if masked {
        let mut key = [0u8; 4];
        read_exact_with_deadline(reader, &mut key, shutdown, false)?;
        Some(key)
    } else {
        None
    };

    // Read payload incrementally in 64 KiB chunks to prevent 16 MiB pre-allocation DoS.
    let mut payload = Vec::with_capacity(payload_len.min(64 * 1024));
    let mut remaining = payload_len;
    let mut chunk = [0u8; 64 * 1024];
    while remaining > 0 {
        let to_read = remaining.min(chunk.len());
        read_exact_with_deadline(reader, &mut chunk[..to_read], shutdown, false)?;
        payload.extend_from_slice(&chunk[..to_read]);
        remaining -= to_read;
    }

    if let Some(key) = mask_key {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= key[i & 3];
        }
    }

    Ok(Some(WsFrame {
        fin,
        opcode,
        payload,
    }))
}

pub fn write_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> io::Result<()> {
    let mut header = Vec::with_capacity(10);
    header.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        header.push(len as u8);
    } else if len <= u16::MAX as usize {
        header.push(126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    stream.write_all(&header)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()
}

// ---------------------------------------------------------------------------
// Pure-Rust SHA-1 (FIPS 180-4) & Base64 Encoder (RFC 4648)
// ---------------------------------------------------------------------------

pub fn compute_ws_accept(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + WS_MAGIC_GUID.len());
    input.extend_from_slice(client_key.as_bytes());
    input.extend_from_slice(WS_MAGIC_GUID.as_bytes());
    let digest = sha1_digest(&input);
    base64_encode(&digest)
}

pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word = u32::from_be_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Self-Contained HTML5 Canvas Live Preview UI
// ---------------------------------------------------------------------------

fn build_preview_html() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OxideReel Live Preview</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #253247;
    --text: #e6edf7;
    --muted: #8fa3bf;
    --accent: #2ee6dc;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }
  .brand { font-weight: 700; letter-spacing: 0.03em; color: var(--accent); }
  .meta { font-size: 13px; color: var(--muted); }
  main {
    display: grid;
    grid-template-columns: 1fr 300px;
    gap: 16px;
    padding: 16px;
    flex: 1;
  }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
  }
  .stage {
    background: #06090e;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
  }
  canvas {
    max-width: 100%;
    max-height: 70vh;
    background: #000;
    border-radius: 6px;
  }
  .transport {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  button {
    background: var(--accent);
    color: #041315;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    cursor: pointer;
  }
  input[type="range"] { flex: 1; accent-color: var(--accent); }
  .sidebar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .param-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 13px;
  }
  .param-row label {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
  }
  .param-row input {
    background: #0b0f17;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 6px 8px;
  }
  .status { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
</style>
</head>
<body>
  <header>
    <div class="brand">OxideReel Live Preview</div>
    <div class="meta" id="filmMeta">Loading spec...</div>
  </header>
  <main>
    <section class="stage">
      <canvas id="canvas" width="1280" height="720"></canvas>
      <div class="transport">
        <button id="playBtn">Play</button>
        <input id="scrubber" type="range" min="0" max="0" value="0" />
        <span class="status" id="frameLabel">F0000</span>
      </div>
      <div class="status" id="renderStats">Connecting...</div>
    </section>
    <aside class="sidebar">
      <div style="font-weight:600;">Parameter Overrides (--set)</div>
      <div id="paramsBox"></div>
      <div class="param-row">
        <label><span>Add custom key</span></label>
        <div style="display:flex;gap:6px;">
          <input id="customKey" placeholder="key" style="flex:1;" />
          <input id="customVal" placeholder="1.0" style="width:70px;" />
          <button id="addParamBtn">+</button>
        </div>
      </div>
    </aside>
  </main>
<script>
(function() {
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const scrubber = document.getElementById('scrubber');
  const playBtn = document.getElementById('playBtn');
  const frameLabel = document.getElementById('frameLabel');
  const filmMeta = document.getElementById('filmMeta');
  const renderStats = document.getElementById('renderStats');
  const paramsBox = document.getElementById('paramsBox');

  let spec = null;
  let playing = false;
  let currentFrame = 0;
  let ws = null;
  let inFlight = false;
  let pendingFrame = null;
  let overrides = {};

  function addParamControl(key, val) {
    overrides[key] = Number(val);
    const row = document.createElement('div');
    row.className = 'param-row';
    const lbl = document.createElement('label');
    const nameSpan = document.createElement('span');
    nameSpan.textContent = key;
    const valSpan = document.createElement('span');
    valSpan.textContent = Number(val).toFixed(3);
    lbl.appendChild(nameSpan);
    lbl.appendChild(valSpan);
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = '0.05';
    inp.value = String(val);
    inp.addEventListener('input', () => {
      const parsed = parseFloat(inp.value);
      if (Number.isFinite(parsed)) {
        overrides[key] = parsed;
        valSpan.textContent = parsed.toFixed(3);
        requestFrame(currentFrame);
      }
    });
    row.appendChild(lbl);
    row.appendChild(inp);
    paramsBox.appendChild(row);
  }

  document.getElementById('addParamBtn').addEventListener('click', () => {
    const k = document.getElementById('customKey').value.trim();
    const v = parseFloat(document.getElementById('customVal').value);
    if (k && Number.isFinite(v)) {
      addParamControl(k, v);
      document.getElementById('customKey').value = '';
      requestFrame(currentFrame);
    }
  });

  function drawBase64Png(b64, frame, elapsedMs) {
    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      frameLabel.textContent = 'F' + String(frame).padStart(4, '0');
      renderStats.textContent = 'WebSocket frame #' + frame + ' rendered in ' + elapsedMs.toFixed(2) + ' ms';
      inFlight = false;
      if (pendingFrame !== null) {
        const next = pendingFrame;
        pendingFrame = null;
        requestFrame(next);
      }
    };
    img.src = 'data:image/png;base64,' + b64;
  }

  function requestFrame(frame) {
    currentFrame = frame;
    scrubber.value = String(frame);
    frameLabel.textContent = 'F' + String(frame).padStart(4, '0');
    if (ws && ws.readyState === WebSocket.OPEN) {
      if (inFlight) {
        pendingFrame = frame;
        return;
      }
      inFlight = true;
      ws.send(JSON.stringify({ type: 'render', frame: frame, overrides: overrides }));
    } else {
      const qs = Object.entries(overrides)
        .map(([k, v]) => 'param.' + encodeURIComponent(k) + '=' + encodeURIComponent(String(v)))
        .join('&');
      const url = '/api/frame/' + frame + (qs ? '?' + qs : '');
      const img = new Image();
      img.onload = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      };
      img.src = url;
    }
  }

  function connectWs() {
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    ws = new WebSocket(proto + location.host + '/ws');
    ws.onopen = () => {
      renderStats.textContent = 'WebSocket connected';
      requestFrame(currentFrame);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'frame') {
          drawBase64Png(msg.png_base64, msg.frame, msg.elapsed_ms || 0);
        } else if (msg.type === 'error') {
          renderStats.textContent = 'Error: ' + msg.error;
          inFlight = false;
        }
      } catch (err) {
        inFlight = false;
      }
    };
    ws.onclose = () => {
      renderStats.textContent = 'WebSocket disconnected (HTTP fallback active)';
    };
  }

  scrubber.addEventListener('input', () => {
    playing = false;
    playBtn.textContent = 'Play';
    requestFrame(parseInt(scrubber.value, 10) || 0);
  });

  playBtn.addEventListener('click', () => {
    playing = !playing;
    playBtn.textContent = playing ? 'Pause' : 'Play';
  });

  setInterval(() => {
    if (!playing || !spec) return;
    const next = (currentFrame + 1) % Math.max(1, spec.total_frames);
    requestFrame(next);
  }, 33);

  fetch('/api/spec').then(r => r.json()).then(data => {
    spec = data;
    canvas.width = data.width;
    canvas.height = data.height;
    scrubber.max = String(Math.max(0, data.total_frames - 1));
    filmMeta.textContent = `${data.title} | ${data.width}x${data.height} @ ${data.fps}fps (${data.total_frames} frames) | ${data.gpu}`;
    addParamControl('crt_strength', data.crt_strength || 0);
    if (data.params) {
      for (const [k, v] of Object.entries(data.params)) {
        addParamControl(k, v);
      }
    }
    connectWs();
  });
})();
</script>
</body>
</html>
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_and_rfc6455_accept_vector() {
        // RFC 6455 section 1.3 official test vector.
        let accept = compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ==");
        assert_eq!(accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");

        // FIPS 180-4 empty input SHA-1.
        let empty = sha1_digest(b"");
        let hex: String = empty.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    }

    #[test]
    fn base64_encodes_standard_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn parse_query_overrides_handles_param_prefix_and_rejects_bad_numbers() {
        let parsed = parse_query_overrides("crt_strength=0.25&param.speed=2.0&t=12345")
            .expect("valid overrides");
        assert_eq!(
            parsed,
            vec![
                ("crt_strength".to_string(), 0.25),
                ("speed".to_string(), 2.0),
            ]
        );
        assert!(parse_query_overrides("speed=notanumber").is_err());
    }

    fn write_masked_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let mut hdr = Vec::new();
        hdr.push(0x80 | (opcode & 0x0F));
        if payload.len() <= 125 {
            hdr.push(0x80 | (payload.len() as u8));
        } else if payload.len() <= u16::MAX as usize {
            hdr.push(0x80 | 126);
            hdr.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        } else {
            hdr.push(0x80 | 127);
            hdr.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        hdr.extend_from_slice(&mask);
        let mut masked = payload.to_vec();
        for (i, b) in masked.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
        stream.write_all(&hdr).unwrap();
        stream.write_all(&masked).unwrap();
        stream.flush().unwrap();
    }

    fn read_http_raw(addr: SocketAddr, req: &str) -> (String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = String::from_utf8_lossy(&raw[..split]).into_owned();
        let body = raw[split + 4..].to_vec();
        (head, body)
    }

    #[test]
    fn preview_server_http_and_websocket_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "oxidereel_preview_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let film_path = tmp_dir.join("preview_test.json");
        std::fs::write(
            &film_path,
            r#"{
                "title": "Preview Test",
                "width": 128,
                "height": 128,
                "fps": 30,
                "scenes": [
                    { "id": "s1", "duration": 1.0, "shader": "crystal_field" }
                ]
            }"#,
        )
        .unwrap();

        let handle = match start_preview_server(PreviewServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            film_path: film_path.clone(),
            force_fallback: false,
        }) {
            Ok(h) => h,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                if std::env::var("OXIDEREEL_ALLOW_NO_GPU").as_deref() == Ok("1")
                    && e.contains("No suitable GPU adapter found")
                {
                    return;
                }
                panic!("start_preview_server failed: {e}");
            }
        };

        let addr = handle.addr();
        assert_ne!(addr.port(), 0);

        let (head_html, body_html) =
            read_http_raw(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(head_html.contains("200 OK"));
        let html_str = String::from_utf8_lossy(&body_html);
        assert!(html_str.contains("<canvas"));

        let (head_spec, body_spec) =
            read_http_raw(addr, "GET /api/spec HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(head_spec.contains("200 OK"));
        let spec_val: Value = serde_json::from_slice(&body_spec).unwrap();
        assert_eq!(spec_val["width"], 128);
        assert_eq!(spec_val["total_frames"], 30);

        let (head_png, body_png) = read_http_raw(
            addr,
            "GET /api/frame/0?param.speed=2.0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(head_png.contains("200 OK"));
        assert!(head_png.to_ascii_lowercase().contains("image/png"));
        assert_eq!(&body_png[..4], b"\x89PNG");

        // Case-insensitive WebSocket upgrade test
        let mut ws = TcpStream::connect(addr).unwrap();
        ws.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let upgrade_req = format!(
            "GET /ws HTTP/1.1\r\nHost: localhost\r\nupgrade: WebSocket\r\nconnection: keep-alive, Upgrade\r\nsec-websocket-key: {ws_key}\r\nsec-websocket-version: 13\r\n\r\n"
        );
        ws.write_all(upgrade_req.as_bytes()).unwrap();
        ws.flush().unwrap();

        let mut hs_buf = [0u8; 1024];
        let mut hs_len = 0usize;
        loop {
            let n = ws.read(&mut hs_buf[hs_len..]).unwrap();
            assert!(n > 0);
            hs_len += n;
            if hs_buf[..hs_len].windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let hs_str = String::from_utf8_lossy(&hs_buf[..hs_len]);
        assert!(hs_str.contains("101 Switching Protocols"));
        assert!(hs_str.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));

        let mut ws_reader = BufReader::new(ws.try_clone().unwrap());
        let no_shutdown = AtomicBool::new(false);

        // Ping -> Pong
        write_masked_ws_frame(&mut ws, 0x9, b"ping42");
        let pong = read_ws_frame(&mut ws_reader, &no_shutdown, false)
            .unwrap()
            .unwrap();
        assert_eq!(pong.opcode, 0xA);
        assert_eq!(pong.payload, b"ping42");

        // Render JSON command -> Frame reply
        write_masked_ws_frame(
            &mut ws,
            0x1,
            br#"{"type":"render","frame":3,"overrides":{"speed":1.5}}"#,
        );
        let reply = read_ws_frame(&mut ws_reader, &no_shutdown, false)
            .unwrap()
            .unwrap();
        assert_eq!(reply.opcode, 0x1);
        let reply_json: Value = serde_json::from_slice(&reply.payload).unwrap();
        assert_eq!(reply_json["type"], "frame");
        assert_eq!(reply_json["frame"], 3);
        assert!(!reply_json["png_base64"].as_str().unwrap().is_empty());

        // Close handshake
        write_masked_ws_frame(&mut ws, 0x8, &1000u16.to_be_bytes());
        let close_reply = read_ws_frame(&mut ws_reader, &no_shutdown, false)
            .unwrap()
            .unwrap();
        assert_eq!(close_reply.opcode, 0x8);

        drop(ws_reader);
        drop(ws);
        handle.shutdown();
        handle.join();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn preview_origin_guard_allows_local_and_rejects_cross_site() {
        assert!(is_allowed_local_origin("http://127.0.0.1:7878"));
        assert!(is_allowed_local_origin("http://localhost:3000"));
        assert!(is_allowed_local_origin("http://[::1]:7878"));
        assert!(!is_allowed_local_origin("https://evil.example"));
        assert!(!is_allowed_local_origin("null"));
        assert!(!is_allowed_local_origin(""));
    }
}
