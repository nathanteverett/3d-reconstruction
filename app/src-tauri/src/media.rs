//! Localhost HTTP media server for `<video>` playback.
//!
//! Serving clip video over standard HTTP on `127.0.0.1` (with RFC 7233 byte-range
//! support) routes playback through WebKit's native AVFoundation media pipeline
//! instead of Tauri's `asset://` `WKURLSchemeHandler`, avoiding cancellation races
//! and stalled seeks during scrubbing and agent jumps.

use super::clip_folder;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const WORKER_THREADS: usize = 8;

pub struct MediaServer {
    port: u16,
    token: String,
    server: Arc<Server>,
}

impl MediaServer {
    pub fn start(home: PathBuf) -> Result<Self, String> {
        let server = Server::http("127.0.0.1:0").map_err(|e| e.to_string())?;
        let port = server
            .server_addr()
            .to_ip()
            .map(|a| a.port())
            .ok_or_else(|| "Media server has no TCP port".to_string())?;
        let token = uuid::Uuid::new_v4().simple().to_string();
        let server = Arc::new(server);
        for _ in 0..WORKER_THREADS {
            let server = server.clone();
            let home = home.clone();
            let token = token.clone();
            std::thread::spawn(move || {
                for request in server.incoming_requests() {
                    handle_request(request, &home, &token);
                }
            });
        }
        Ok(Self {
            port,
            token,
            server,
        })
    }

    pub fn clip_url(&self, clip_id: &str, source_path: &Path) -> String {
        let ext = normalized_extension(source_path);
        format!(
            "http://127.0.0.1:{}/media/{}/{}.{}",
            self.port, self.token, clip_id, ext
        )
    }

    pub fn shutdown(&self) {
        self.server.unblock();
    }
}

fn normalized_extension(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("mov") => "mov",
        Some("m4v") => "m4v",
        _ => "mp4",
    }
}

fn content_type(path: &Path) -> &'static str {
    match normalized_extension(path) {
        "mov" => "video/quicktime",
        "m4v" => "video/x-m4v",
        _ => "video/mp4",
    }
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("valid ASCII HTTP header")
}

/// Parses a single HTTP byte range (`bytes=start-end`, `bytes=start-`, or `bytes=-suffix`).
/// Returns inclusive `(start, end)` clamped to `file_len - 1`, or `None` if unsatisfiable/invalid.
fn parse_range(raw: &str, file_len: u64) -> Option<(u64, u64)> {
    if file_len == 0 {
        return None;
    }
    let spec = raw.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    let start_s = start_s.trim();
    let end_s = end_s.trim();
    if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let len = suffix.min(file_len);
        Some((file_len - len, file_len - 1))
    } else {
        let start: u64 = start_s.parse().ok()?;
        if start >= file_len {
            return None;
        }
        let end = if end_s.is_empty() {
            file_len - 1
        } else {
            let parsed: u64 = end_s.parse().ok()?;
            if parsed < start {
                return None;
            }
            parsed.min(file_len - 1)
        };
        Some((start, end))
    }
}

fn parse_clip_route<'a>(url: &'a str, expected_token: &str) -> Result<&'a str, StatusCode> {
    let path = url.split('?').next().unwrap_or(url);
    let mut parts = path.split('/').filter(|p| !p.is_empty());
    if parts.next() != Some("media") {
        return Err(StatusCode(404));
    }
    let Some(token) = parts.next() else {
        return Err(StatusCode(403));
    };
    if token != expected_token {
        return Err(StatusCode(403));
    }
    let Some(segment) = parts.next() else {
        return Err(StatusCode(404));
    };
    if parts.next().is_some() {
        return Err(StatusCode(404));
    }
    Ok(segment.split('.').next().unwrap_or(segment))
}

fn clip_source_path(home: &Path, clip_id: &str) -> Option<PathBuf> {
    let folder = clip_folder(home, clip_id).ok()?;
    let text = fs::read_to_string(folder.join("clip.json")).ok()?;
    let summary: Value = serde_json::from_str(&text).ok()?;
    let path = PathBuf::from(summary["source_path"].as_str()?);
    path.is_file().then_some(path)
}

fn handle_request(request: Request, home: &Path, expected_token: &str) {
    if request.method() == &Method::Options {
        let response = Response::empty(StatusCode(204))
            .with_header(header("Access-Control-Allow-Origin", "*"))
            .with_header(header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS"))
            .with_header(header("Access-Control-Allow-Headers", "Range"));
        let _ = request.respond(response);
        return;
    }

    if !matches!(request.method(), Method::Get | Method::Head) {
        let _ = request.respond(Response::empty(StatusCode(405)));
        return;
    }

    let clip_id = match parse_clip_route(request.url(), expected_token) {
        Ok(id) => id,
        Err(status) => {
            let _ = request.respond(Response::empty(status));
            return;
        }
    };

    let Some(source_path) = clip_source_path(home, clip_id) else {
        let _ = request.respond(Response::empty(StatusCode(404)));
        return;
    };

    let Ok(mut file) = File::open(&source_path) else {
        let _ = request.respond(Response::empty(StatusCode(404)));
        return;
    };
    let Ok(file_len) = file.metadata().map(|m| m.len()) else {
        let _ = request.respond(Response::empty(StatusCode(500)));
        return;
    };

    let mime = content_type(&source_path);
    let range_header = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("Range"))
        .map(|h| h.value.as_str().to_owned());

    let common_headers = || {
        vec![
            header("Content-Type", mime),
            header("Accept-Ranges", "bytes"),
            header("Cache-Control", "no-store"),
            header("Access-Control-Allow-Origin", "*"),
        ]
    };

    if request.method() == &Method::Head {
        let mut headers = common_headers();
        headers.push(header("Content-Length", &file_len.to_string()));
        let response = Response::new(StatusCode(200), headers, std::io::empty(), None, None);
        let _ = request.respond(response);
        return;
    }

    if let Some(raw_range) = range_header {
        let Some((start, end)) = parse_range(&raw_range, file_len) else {
            let response = Response::empty(StatusCode(416))
                .with_header(header("Content-Range", &format!("bytes */{file_len}")))
                .with_header(header("Accept-Ranges", "bytes"))
                .with_header(header("Access-Control-Allow-Origin", "*"));
            let _ = request.respond(response);
            return;
        };
        if file.seek(SeekFrom::Start(start)).is_err() {
            let _ = request.respond(Response::empty(StatusCode(500)));
            return;
        }
        let len = end - start + 1;
        let mut headers = common_headers();
        headers.push(header(
            "Content-Range",
            &format!("bytes {start}-{end}/{file_len}"),
        ));
        let response = Response::new(
            StatusCode(206),
            headers,
            file.take(len),
            usize::try_from(len).ok(),
            None,
        );
        let _ = request.respond(response);
        return;
    }

    let response = Response::new(
        StatusCode(200),
        common_headers(),
        file,
        usize::try_from(file_len).ok(),
        None,
    );
    let _ = request.respond(response);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use std::net::TcpStream;

    fn send_raw(port: u16, request: &str) -> (String, Vec<u8>) {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();
        let split = bytes
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = String::from_utf8_lossy(&bytes[..split]).into_owned();
        let body = bytes[split + 4..].to_vec();
        (head, body)
    }

    #[test]
    fn parses_standard_suffix_and_invalid_ranges() {
        assert_eq!(parse_range("bytes=0-1", 100), Some((0, 1)));
        assert_eq!(parse_range("bytes=10-", 100), Some((10, 99)));
        assert_eq!(parse_range("bytes=50-500", 100), Some((50, 99)));
        assert_eq!(parse_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=-500", 100), Some((0, 99)));
        assert_eq!(parse_range("bytes=100-101", 100), None);
        assert_eq!(parse_range("bytes=20-10", 100), None);
        assert_eq!(parse_range("bytes=-0", 100), None);
        assert_eq!(parse_range("bytes=0-0", 0), None);
    }

    #[test]
    fn serves_head_full_and_partial_ranges_with_token_auth() {
        let home = std::env::temp_dir().join(format!("motion-media-{}", uuid::Uuid::new_v4()));
        let clip_id = "deadbeef";
        let clip_dir = home.join("library").join(clip_id);
        fs::create_dir_all(&clip_dir).unwrap();
        let video_path = home.join("sample.mov");
        let payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        fs::write(&video_path, &payload).unwrap();
        fs::write(
            clip_dir.join("clip.json"),
            json!({"id": clip_id, "source_path": video_path}).to_string(),
        )
        .unwrap();

        let server = MediaServer::start(home.clone()).unwrap();
        let url = server.clip_url(clip_id, &video_path);
        let path = url.strip_prefix(&format!("http://127.0.0.1:{}", server.port)).unwrap();

        // Wrong token is rejected.
        let (head, _) = send_raw(
            server.port,
            &format!("GET /media/wrongtoken/{clip_id}.mov HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        );
        assert!(head.starts_with("HTTP/1.1 403"), "{head}");

        // HEAD returns length, MIME type, no chunked encoding, and empty body.
        let (head, body) = send_raw(
            server.port,
            &format!("HEAD {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        );
        let head_lower = head.to_ascii_lowercase();
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        assert!(head_lower.contains("content-type: video/quicktime"), "{head}");
        assert!(head_lower.contains("accept-ranges: bytes"), "{head}");
        assert_eq!(head_lower.matches("content-length:").count(), 1, "{head}");
        assert!(head_lower.contains("content-length: 1024"), "{head}");
        assert!(!head_lower.contains("transfer-encoding:"), "{head}");
        assert!(body.is_empty(), "HEAD body should be empty, got {} bytes", body.len());

        // 2-byte AVFoundation probe range.
        let (head, body) = send_raw(
            server.port,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nRange: bytes=0-1\r\nConnection: close\r\n\r\n"),
        );
        let head_lower = head.to_ascii_lowercase();
        assert!(head.starts_with("HTTP/1.1 206"), "{head}");
        assert!(head_lower.contains("content-range: bytes 0-1/1024"), "{head}");
        assert_eq!(head_lower.matches("content-length:").count(), 1, "{head}");
        assert!(head_lower.contains("content-length: 2"), "{head}");
        assert_eq!(body, &payload[0..2]);

        // Open-ended range near EOF (like reading moov atom).
        let (head, body) = send_raw(
            server.port,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nRange: bytes=900-\r\nConnection: close\r\n\r\n"),
        );
        assert!(head.starts_with("HTTP/1.1 206"), "{head}");
        assert!(head.to_ascii_lowercase().contains("content-range: bytes 900-1023/1024"), "{head}");
        assert_eq!(body, &payload[900..]);

        // Unsatisfiable range returns 416.
        let (head, _) = send_raw(
            server.port,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nRange: bytes=2000-2100\r\nConnection: close\r\n\r\n"),
        );
        assert!(head.starts_with("HTTP/1.1 416"), "{head}");
        assert!(head.to_ascii_lowercase().contains("content-range: bytes */1024"), "{head}");

        // Full GET returns entire payload.
        let (head, body) = send_raw(
            server.port,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        );
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        assert_eq!(body, payload);

        server.shutdown();
        fs::remove_dir_all(home).unwrap();
    }
}
