//! Motion Study desktop shell.
//!
//! The heavy lifting happens in the Python engine (`python -m motion_tool ...`). This side:
//! - runs the engine and forwards its JSON-lines progress to the window as `engine` events;
//! - reads the motion library (`<app home>/library/<clip id>/...`);
//! - runs the agent bridge: a localhost HTTP listener that the MCP server calls for `show_moment`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State};

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct Settings {
    /// Python interpreter that has the `motion_tool` package installed.
    python: String,
    /// 3D model: "none", "debug-flat" or "module:factory".
    lifter: String,
    /// Extra folder added to PYTHONPATH so a custom model module can be imported.
    lifter_path: String,
    /// "auto", "mps", "cuda" or "cpu".
    device: String,
    /// Optional Hugging Face cache folder for the 2D frontend weights.
    hf_home: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            python: default_python(),
            lifter: "none".into(),
            lifter_path: String::new(),
            device: "auto".into(),
            hf_home: default_hf_home(),
        }
    }
}

fn default_python() -> String {
    if let Ok(path) = std::env::var("MOTION_STUDY_PYTHON") {
        return path;
    }
    // Development checkout: the repository's virtual environment.
    let repo_venv = repo_venv_python();
    if repo_venv.exists() {
        return repo_venv.to_string_lossy().into_owned();
    }
    "python3".into()
}

/// `<repo>/.venv/bin/python`, built without following links. A virtual environment's
/// `python` is a link to the base interpreter, and resolving it would lose the environment
/// (and its installed packages).
fn repo_venv_python() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest.parent().and_then(Path::parent).unwrap_or(manifest);
    repo.join(".venv").join("bin").join("python")
}

/// The repository's model cache, when the 2D models were downloaded there.
fn default_hf_home() -> String {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cache = manifest.parent().and_then(Path::parent).unwrap_or(manifest).join(".cache").join("huggingface");
    if cache.join("hub").is_dir() {
        cache.to_string_lossy().into_owned()
    } else {
        String::new()
    }
}

/// The Python inside a chosen folder: the folder itself if it is an environment, or its
/// `.venv` / `venv` environment if it is a project folder.
fn python_in_folder(folder: &Path) -> Option<PathBuf> {
    [folder.to_path_buf(), folder.join(".venv"), folder.join("venv")]
        .into_iter()
        .flat_map(|env| [env.join("bin").join("python3"), env.join("bin").join("python")])
        .find(|candidate| candidate.is_file())
}

/// Earlier builds saved the resolved base interpreter instead of the environment's Python,
/// and left the model cache blank even when the repository holds the 2D models.
/// Put the environment back when the saved path is exactly what the old code produced.
fn repair_python(settings: &mut Settings) {
    if settings.hf_home.trim().is_empty() {
        settings.hf_home = default_hf_home();
    }
    let venv = repo_venv_python();
    if let Ok(resolved) = venv.canonicalize() {
        if Path::new(&settings.python) == resolved {
            settings.python = venv.to_string_lossy().into_owned();
        }
    }
}

struct AppState {
    home: PathBuf,
    engine: Arc<Mutex<Option<Child>>>,
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn app_home(app: &AppHandle) -> PathBuf {
    if let Ok(dir) = std::env::var("MOTION_STUDY_HOME") {
        return PathBuf::from(dir);
    }
    app.path().app_data_dir().expect("app data folder")
}

fn library(home: &Path) -> PathBuf {
    home.join("library")
}

fn settings_path(home: &Path) -> PathBuf {
    home.join("settings.json")
}

fn read_settings(home: &Path) -> Settings {
    let mut settings: Settings = fs::read_to_string(settings_path(home))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    repair_python(&mut settings);
    settings
}

/// Clip ids are hex digests; refuse anything that could walk out of the library.
fn clip_folder(home: &Path, clip_id: &str) -> Result<PathBuf, String> {
    if clip_id.is_empty() || !clip_id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("Not a clip id: {clip_id}"));
    }
    Ok(library(home).join(clip_id))
}

fn engine_command(home: &Path, settings: &Settings, args: &[&str]) -> Command {
    let mut command = Command::new(&settings.python);
    command.arg("-m").arg("motion_tool").args(args);
    command.env("MOTION_STUDY_HOME", home);
    command.env("PYTHONUNBUFFERED", "1");
    command.env("MOTION_STUDY_LIFTER", &settings.lifter);
    if !settings.hf_home.trim().is_empty() {
        command.env("HF_HOME", settings.hf_home.trim());
    }
    if !settings.lifter_path.trim().is_empty() {
        let existing = std::env::var("PYTHONPATH").unwrap_or_default();
        let joined = if existing.is_empty() {
            settings.lifter_path.trim().to_string()
        } else {
            format!("{}:{existing}", settings.lifter_path.trim())
        };
        command.env("PYTHONPATH", joined);
    }
    command
}

fn run_engine_json(home: &Path, settings: &Settings, args: &[&str]) -> Result<Value, String> {
    let output = engine_command(home, settings, args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Couldn't start Python at {}: {e}", settings.python))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().rev().find(|l| l.trim_start().starts_with('{'));
    match line {
        Some(text) => serde_json::from_str(text).map_err(|e| format!("Unexpected engine output: {e}")),
        None => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no output");
            Err(format!("The engine didn't respond: {last}"))
        }
    }
}

#[tauri::command]
fn get_settings(state: State<AppState>) -> Settings {
    read_settings(&state.home)
}

#[tauri::command]
fn save_settings(state: State<AppState>, settings: Settings) -> Result<(), String> {
    fs::create_dir_all(&state.home).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?;
    fs::write(settings_path(&state.home), text).map_err(|e| e.to_string())
}

#[tauri::command]
async fn doctor(state: State<'_, AppState>) -> Result<Value, String> {
    let home = state.home.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let settings = read_settings(&home);
        run_engine_json(&home, &settings, &["doctor", "--json"])
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn download_models(state: State<'_, AppState>) -> Result<Value, String> {
    let home = state.home.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let settings = read_settings(&home);
        run_engine_json(&home, &settings, &["download-models"])
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn probe_video(state: State<'_, AppState>, path: String) -> Result<Value, String> {
    let home = state.home.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let settings = read_settings(&home);
        run_engine_json(&home, &settings, &["probe", &path, "--json"])
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn start_processing(app: AppHandle, state: State<AppState>, path: String) -> Result<(), String> {
    let mut slot = state.engine.lock().map_err(|e| e.to_string())?;
    if slot.is_some() {
        return Err("A video is already being processed.".into());
    }
    let settings = read_settings(&state.home);
    let mut child = engine_command(
        &state.home,
        &settings,
        &["run", &path, "--progress", "jsonl", "--device", &settings.device],
    )
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(|e| format!("Couldn't start Python at {}: {e}", settings.python))?;

    let stdout = child.stdout.take().ok_or("no engine output")?;
    let mut stderr = child.stderr.take().ok_or("no engine error output")?;
    *slot = Some(child);
    drop(slot);

    // Keep the tail of stderr for crash reports.
    let stderr_tail = Arc::new(Mutex::new(String::new()));
    let tail = stderr_tail.clone();
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        let start = text.len().saturating_sub(4000);
        *tail.lock().unwrap() = text[text.floor_char_boundary(start)..].to_string();
    });

    let engine = state.engine.clone();
    std::thread::spawn(move || {
        let mut finished = false;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                if matches!(event["event"].as_str(), Some("done") | Some("error")) {
                    finished = true;
                }
                let _ = app.emit("engine", event);
            }
        }
        let status = engine.lock().ok().and_then(|mut slot| slot.take()).and_then(|mut c| c.wait().ok());
        if !finished {
            std::thread::sleep(std::time::Duration::from_millis(200));
            let detail = stderr_tail.lock().map(|t| t.clone()).unwrap_or_default();
            let last = detail.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
            let cancelled = status.map(|s| !s.success() && s.code().is_none()).unwrap_or(false);
            let _ = app.emit(
                "engine",
                if cancelled {
                    json!({"event": "cancelled"})
                } else {
                    json!({"event": "error", "code": "crashed",
                           "message": format!("Processing stopped unexpectedly. {last}")})
                },
            );
        }
    });
    Ok(())
}

#[tauri::command]
fn cancel_processing(state: State<AppState>) -> Result<(), String> {
    if let Some(child) = state.engine.lock().map_err(|e| e.to_string())?.as_mut() {
        child.kill().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn list_clips(state: State<AppState>) -> Vec<Value> {
    let mut clips: Vec<Value> = fs::read_dir(library(&state.home))
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|e| e.path().join("motion.json").exists())
                .filter_map(|e| fs::read_to_string(e.path().join("clip.json")).ok())
                .filter_map(|text| serde_json::from_str::<Value>(&text).ok())
                .map(|mut clip| {
                    let id = clip["id"].as_str().unwrap_or_default().to_string();
                    let folder = library(&state.home).join(&id);
                    clip["thumbnail"] = json!(folder.join("thumb.jpg").to_string_lossy());
                    clip["source_exists"] =
                        json!(Path::new(clip["source_path"].as_str().unwrap_or("")).exists());
                    clip
                })
                .collect()
        })
        .unwrap_or_default();
    clips.sort_by(|a, b| b["created"].as_str().cmp(&a["created"].as_str()));
    clips
}

#[tauri::command]
fn load_clip(state: State<AppState>, clip_id: String) -> Result<Value, String> {
    let folder = clip_folder(&state.home, &clip_id)?;
    let read = |name: &str| fs::read_to_string(folder.join(name)).map_err(|e| format!("{name}: {e}"));
    let summary: Value = serde_json::from_str(&read("clip.json")?).map_err(|e| e.to_string())?;
    let motion: Value = serde_json::from_str(&read("motion.json")?).map_err(|e| e.to_string())?;
    let moments: Value = read("moments.json")
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| json!([]));
    let source = summary["source_path"].as_str().unwrap_or("").to_string();
    Ok(json!({
        "summary": summary,
        "motion": motion,
        "moments": moments,
        "source_exists": Path::new(&source).exists(),
    }))
}

#[tauri::command]
fn clear_moments(state: State<AppState>, clip_id: String) -> Result<(), String> {
    let path = clip_folder(&state.home, &clip_id)?.join("moments.json");
    if path.exists() {
        fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn export_motion(state: State<AppState>, clip_id: String, destination: String) -> Result<(), String> {
    let source = clip_folder(&state.home, &clip_id)?.join("motion.json");
    fs::copy(source, destination).map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
fn python_from_folder(folder: String) -> Result<String, String> {
    python_in_folder(Path::new(&folder))
        .map(|path| path.to_string_lossy().into_owned())
        .ok_or_else(|| {
            "No Python environment in that folder. Choose the project folder or its environment folder."
                .to_string()
        })
}

#[tauri::command]
fn agent_setup(state: State<AppState>) -> Value {
    let settings = read_settings(&state.home);
    let home = state.home.to_string_lossy().to_string();
    let mut env = json!({"MOTION_STUDY_HOME": home});
    if !settings.hf_home.trim().is_empty() {
        env["HF_HOME"] = json!(settings.hf_home.trim());
    }
    json!({
        "json": {"mcpServers": {"motion-study": {
            "command": settings.python,
            "args": ["-m", "motion_tool", "mcp"],
            "env": env,
        }}},
        "claude_code": format!(
            "claude mcp add motion-study --env MOTION_STUDY_HOME=\"{home}\" -- \"{}\" -m motion_tool mcp",
            settings.python
        ),
        "library": library(&state.home).to_string_lossy(),
    })
}

/// Localhost listener for `show_moment` from the MCP server. Writes bridge.json with port and token.
fn start_bridge(app: AppHandle, home: PathBuf) {
    let server = match tiny_http::Server::http("127.0.0.1:0") {
        Ok(server) => server,
        Err(error) => {
            eprintln!("Agent bridge unavailable: {error}");
            return;
        }
    };
    let port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or(0);
    let token = uuid::Uuid::new_v4().simple().to_string();
    let _ = fs::create_dir_all(&home);
    let _ = fs::write(
        home.join("bridge.json"),
        json!({"port": port, "token": token, "pid": std::process::id()}).to_string(),
    );
    std::thread::spawn(move || {
        for mut request in server.incoming_requests() {
            let authorised = request
                .headers()
                .iter()
                .any(|h| h.field.equiv("X-Motion-Token") && h.value.as_str() == token);
            let reply = |status: u16, body: Value| {
                tiny_http::Response::from_string(body.to_string()).with_status_code(status)
            };
            if !authorised {
                let _ = request.respond(reply(403, json!({"ok": false})));
                continue;
            }
            if request.method() != &tiny_http::Method::Post || request.url() != "/show_moment" {
                let _ = request.respond(reply(404, json!({"ok": false})));
                continue;
            }
            let mut body = String::new();
            let _ = request.as_reader().take(64 * 1024).read_to_string(&mut body);
            let Ok(mut moment) = serde_json::from_str::<Value>(&body) else {
                let _ = request.respond(reply(400, json!({"ok": false})));
                continue;
            };
            let clip_id = moment["clip_id"].as_str().unwrap_or("").to_string();
            let Ok(folder) = clip_folder(&home, &clip_id) else {
                let _ = request.respond(reply(400, json!({"ok": false})));
                continue;
            };
            moment["created"] = json!(now_secs());
            let path = folder.join("moments.json");
            let mut list: Vec<Value> = fs::read_to_string(&path)
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or_default();
            list.push(moment.clone());
            let _ = fs::write(&path, serde_json::to_string_pretty(&list).unwrap_or_default());
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
            let _ = app.emit("agent-moment", moment);
            let _ = request.respond(reply(200, json!({"ok": true})));
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let home = app_home(app.handle());
            fs::create_dir_all(library(&home))?;
            start_bridge(app.handle().clone(), home.clone());
            app.manage(AppState { home, engine: Arc::new(Mutex::new(None)) });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            doctor,
            download_models,
            probe_video,
            start_processing,
            cancel_processing,
            list_clips,
            load_clip,
            clear_moments,
            export_motion,
            python_from_folder,
            agent_setup
        ])
        .build(tauri::generate_context!())
        .expect("error while building Motion Study");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = handle.try_state::<AppState>() {
                if let Ok(mut slot) = state.engine.lock() {
                    if let Some(child) = slot.as_mut() {
                        let _ = child.kill();
                    }
                }
                let _ = fs::remove_file(state.home.join("bridge.json"));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("motion-study-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn project_folder_finds_its_venv_without_resolving_links() {
        let project = scratch("project");
        let bin = project.join(".venv").join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(project.join("base-python"), "").unwrap();
        std::os::unix::fs::symlink(project.join("base-python"), bin.join("python3")).unwrap();
        assert_eq!(python_in_folder(&project), Some(bin.join("python3")));
        assert_eq!(python_in_folder(&project.join(".venv")), Some(bin.join("python3")));
        assert_eq!(python_in_folder(&project.join("missing")), None);
        fs::remove_dir_all(&project).unwrap();
    }

    #[test]
    fn default_python_is_not_resolved() {
        let venv = repo_venv_python();
        assert!(venv.ends_with(".venv/bin/python"));
        assert!(!venv.to_string_lossy().contains(".."));
    }

    #[test]
    fn repair_restores_the_venv_python_saved_by_older_builds() {
        let venv = repo_venv_python();
        let Ok(resolved) = venv.canonicalize() else { return };
        let mut settings = Settings { python: resolved.to_string_lossy().into_owned(), ..Settings::default() };
        repair_python(&mut settings);
        assert_eq!(Path::new(&settings.python), venv);
        let mut custom = Settings { python: "/usr/bin/python3".into(), ..Settings::default() };
        repair_python(&mut custom);
        assert_eq!(custom.python, "/usr/bin/python3");
    }
}
