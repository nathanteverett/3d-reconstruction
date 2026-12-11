//! One local agent turn per send. A returned thread ID carries conversation history
//! into the next turn. MCP configuration is scoped to these child processes.
use super::{AppState, Settings, read_settings};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{State, ipc::Channel};

#[derive(Default, Clone)]
pub struct Chat(Arc<Mutex<Option<Active>>>);

struct Active {
    child: Child,
    stopped: bool,
}

impl Chat {
    pub fn stop(&self) -> Result<(), String> {
        let mut slot = self.0.lock().map_err(|e| e.to_string())?;
        if let Some(active) = slot.as_mut() {
            active.stopped = true;
            // Kill the process group we created so the MCP engine also stops.
            #[cfg(unix)]
            unsafe {
                libc::killpg(active.child.id() as i32, libc::SIGKILL);
            }
            active
                .child
                .kill()
                .or_else(|e| match active.child.try_wait()? {
                    Some(_) => Ok(()),
                    None => Err(e),
                })
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Question {
    #[serde(default)]
    agent: ChatAgent,
    message: String,
    thread_id: Option<uuid::Uuid>,
    clip_id: Option<String>,
    time: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Reply {
    thread_id: String,
    text: String,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Harness {
    #[default]
    Codex,
    Claude,
}

impl Harness {
    fn binary(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ChatAgent {
    harness: Harness,
    model: String,
    effort: String,
    instructions: String,
}

const MOTION_INSTRUCTIONS: &str = "You are the assistant inside Motion Study. Use the motion-study tools for clip questions. Read describe_motion before interpreting joint data. Use show_moment for a time you cite. Answer concisely in Markdown. Use a table when comparing measurements.";
const MOTION_TOOLS: [&str; 4] = [
    "list_motions",
    "describe_motion",
    "get_positions",
    "show_moment",
];

fn cli_path(harness: Harness) -> PathBuf {
    let binary = harness.binary();
    let mut directories =
        env::split_paths(&env::var_os("PATH").unwrap_or_default()).collect::<Vec<_>>();
    if let Some(home) = env::var_os("HOME") {
        directories.push(PathBuf::from(home).join(".local/bin"));
    }
    directories.extend(
        [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/Applications/Codex.app/Contents/Resources",
            "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS",
        ]
        .map(PathBuf::from),
    );
    directories
        .into_iter()
        .map(|dir| dir.join(binary))
        .find(|path| path.is_file())
        .unwrap_or_else(|| binary.into())
}

fn codex_command(
    home: &Path,
    settings: &Settings,
    question: &Question,
    instructions: &str,
) -> Command {
    let mut command = Command::new(cli_path(Harness::Codex));
    command.args([
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--sandbox",
        "read-only",
        "--disable",
        "apps",
        "--disable",
        "shell_tool",
        "-c",
        "approval_policy=\"never\"",
        "-c",
        "mcp_servers.motion-study.required=true",
        "-c",
        "mcp_servers.motion-study.args=[\"-m\",\"motion_tool\",\"mcp\"]",
    ]);
    command.args([
        "-c",
        &format!("developer_instructions={}", json!(instructions)),
    ]);
    for (key, value) in [
        ("command", json!(settings.python)),
        ("env.MOTION_STUDY_HOME", json!(home)),
    ] {
        command.args(["-c", &format!("mcp_servers.motion-study.{key}={value}")]);
    }
    for tool in MOTION_TOOLS {
        command.args([
            "-c",
            &format!("mcp_servers.motion-study.tools.{tool}.approval_mode=\"approve\""),
        ]);
    }
    if let Some(id) = question.thread_id {
        command.arg("resume").arg(id.to_string());
    }
    if !question.agent.model.is_empty() {
        command.arg(format!("--model={}", question.agent.model));
    }
    if !question.agent.effort.is_empty() {
        command.args([
            "-c",
            &format!("model_reasoning_effort={}", json!(question.agent.effort)),
        ]);
    }
    command.arg("-");
    command
}

fn claude_command(
    home: &Path,
    settings: &Settings,
    question: &Question,
    instructions: &str,
) -> Command {
    let mut command = Command::new(cli_path(Harness::Claude));
    let mcp = json!({"mcpServers": {"motion-study": {
        "command": settings.python, "args": ["-m", "motion_tool", "mcp"],
        "env": {"MOTION_STUDY_HOME": home}
    }}});
    command.args([
        "--print",
        "--output-format",
        "stream-json",
        "--verbose",
        "--tools",
        "",
        "--permission-mode",
        "dontAsk",
        "--strict-mcp-config",
        "--mcp-config",
        &mcp.to_string(),
        "--allowedTools",
    ]);
    command.args(MOTION_TOOLS.map(|name| format!("mcp__motion-study__{name}")));
    command.args(["--append-system-prompt", instructions]);
    if !question.agent.model.is_empty() {
        command.arg(format!("--model={}", question.agent.model));
    }
    if !question.agent.effort.is_empty() {
        command.arg(format!("--effort={}", question.agent.effort));
    }
    if let Some(id) = question.thread_id {
        command.arg("--resume").arg(id.to_string());
    }
    command
}

fn command(home: &Path, settings: &Settings, question: &Question) -> Command {
    let instructions = format!("{MOTION_INSTRUCTIONS}\n{}", question.agent.instructions);
    let mut command = match question.agent.harness {
        Harness::Codex => codex_command(home, settings, question, &instructions),
        Harness::Claude => claude_command(home, settings, question, &instructions),
    };
    command
        .current_dir(home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
}

fn run(
    home: &Path,
    chat: &Chat,
    question: Question,
    progress: impl Fn(&str),
) -> Result<Reply, String> {
    if question.message.trim().is_empty() {
        return Err("Enter a question first.".into());
    }
    let mut slot = chat.0.lock().map_err(|e| e.to_string())?;
    if slot.is_some() {
        return Err("An agent is still answering the previous question.".into());
    }
    let binary = question.agent.harness.binary();
    let mut child = command(home, &read_settings(home), &question)
        .spawn()
        .map_err(|e| {
            format!("Could not start {binary}. Check that its CLI is installed and signed in. {e}")
        })?;
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    *slot = Some(Active {
        child,
        stopped: false,
    });
    drop(slot);
    progress("Waiting for a reply…");
    // Drain diagnostics concurrently, retaining only the last meaningful line.
    let diagnostic = std::thread::spawn(move || {
        BufReader::new(stderr)
            .lines()
            .map_while(Result::ok)
            .filter(|s| !s.trim().is_empty())
            .last()
            .unwrap_or_default()
    });
    let context = question.clip_id.map_or_else(
        || "Library view. No clip selected.".to_string(),
        |id| format!("Open clip ID {id}, playhead {:.3} seconds.", question.time),
    );
    let sent = writeln!(
        stdin,
        "Motion Study viewer: {context}\n\n{}",
        question.message
    );
    drop(stdin);
    let mut thread = question.thread_id.map(|id| id.to_string());
    let mut answer = String::new();
    let mut failure = None;
    let mut completed = false;
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        let Ok(event) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if question.agent.harness == Harness::Claude {
            match event["type"].as_str() {
                Some("assistant") => {
                    if let Some(parts) = event["message"]["content"].as_array() {
                        for part in parts {
                            if part["type"] == "tool_use" {
                                let name = part["name"].as_str().unwrap_or("tool");
                                progress(&format!(
                                    "Using {}…",
                                    name.trim_start_matches("mcp__motion-study__")
                                ));
                            }
                        }
                    }
                }
                Some("result") => {
                    thread = event["session_id"].as_str().map(String::from);
                    answer = event["result"].as_str().unwrap_or_default().into();
                    completed = event["subtype"] == "success" && event["is_error"] != true;
                    if !completed {
                        failure = Some(if answer.is_empty() {
                            event["errors"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(" ")
                        } else {
                            answer.clone()
                        });
                    }
                }
                _ => {}
            }
            continue;
        }
        let item = &event["item"];
        match event["type"].as_str() {
            Some("thread.started") => thread = event["thread_id"].as_str().map(String::from),
            Some("item.started") if item["type"] == "mcp_tool_call" => {
                let status = match item["tool"].as_str() {
                    Some("list_motions") => "Checking your library…",
                    Some("describe_motion") => "Reading clip details…",
                    Some("get_positions") => "Reading joint positions…",
                    Some("show_moment") => "Moving the playhead…",
                    _ => "Checking motion data…",
                };
                progress(status);
            }
            Some("item.completed") if item["type"] == "agent_message" => {
                if let Some(text) = item["text"].as_str() {
                    if item["phase"] == "commentary" {
                        progress(text);
                    } else {
                        answer = text.to_owned();
                    }
                }
            }
            Some("turn.failed") => failure = event["error"]["message"].as_str().map(String::from),
            Some("error") => failure = event["message"].as_str().map(String::from),
            Some("turn.completed") => completed = true,
            _ => {}
        }
    }
    let mut slot = chat.0.lock().map_err(|e| e.to_string())?;
    let mut active = slot.take().unwrap();
    let status = active.child.wait().map_err(|e| e.to_string())?;
    drop(slot);
    let diagnostic = diagnostic.join().unwrap_or_default();
    if active.stopped {
        return Err("Reply stopped.".into());
    }
    if !status.success() || !completed || answer.trim().is_empty() {
        let detail = failure.filter(|s| !s.is_empty()).unwrap_or(diagnostic);
        return Err(format!("{binary} could not finish the reply. {detail}"));
    }
    sent.map_err(|e| e.to_string())?;
    Ok(Reply {
        thread_id: thread.ok_or("The agent did not return a conversation ID.")?,
        text: answer,
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatModel {
    id: String,
    label: String,
    efforts: Vec<String>,
    default_effort: String,
}

fn catalog(bytes: &[u8]) -> Vec<ChatModel> {
    let parsed: Value = serde_json::from_slice(bytes).unwrap_or_default();
    let mut models: Vec<_> = parsed["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m["visibility"] == "list")
        .collect();
    models.sort_by_key(|m| m["priority"].as_i64().unwrap_or(i64::MAX));
    models
        .into_iter()
        .filter_map(|m| {
            let id = m["slug"].as_str()?;
            Some(ChatModel {
                id: id.into(),
                label: m["display_name"].as_str().unwrap_or(id).into(),
                efforts: m["supported_reasoning_levels"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|level| level["effort"].as_str().map(String::from))
                    .collect(),
                default_effort: m["default_reasoning_level"].as_str().unwrap_or("").into(),
            })
        })
        .collect()
}

#[tauri::command]
pub async fn codex_chat_models() -> Result<Vec<ChatModel>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let home = env::var_os("CODEX_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".codex")));
        if let Some(bytes) = home.and_then(|p| std::fs::read(p.join("models_cache.json")).ok()) {
            let models = catalog(&bytes);
            if !models.is_empty() {
                return models;
            }
        }
        Command::new(cli_path(Harness::Codex))
            .args(["debug", "models", "--bundled"])
            .output()
            .map(|result| catalog(&result.stdout))
            .unwrap_or_default()
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn send_chat(
    state: State<'_, AppState>,
    question: Question,
    progress: Channel<String>,
) -> Result<Reply, String> {
    let home = state.home.clone();
    let chat = state.chat.clone();
    tauri::async_runtime::spawn_blocking(move || {
        run(&home, &chat, question, |s| {
            let _ = progress.send(s.into());
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn stop_chat(state: State<AppState>) -> Result<(), String> {
    state.chat.stop()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_effort_and_session_reach_the_selected_cli() {
        let id = uuid::Uuid::new_v4();
        for harness in [Harness::Codex, Harness::Claude] {
            let question = Question {
                agent: ChatAgent {
                    harness,
                    model: "sample-model".into(),
                    effort: "high".into(),
                    instructions: "Use short answers.".into(),
                },
                message: "Follow up".into(),
                thread_id: Some(id),
                clip_id: None,
                time: 0.0,
            };
            let cmd = command(Path::new("/tmp"), &Settings::default(), &question);
            let args: Vec<_> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(Path::new(cmd.get_program()).ends_with(harness.binary()));
            assert!(args.iter().any(|a| a == "--model=sample-model"));
            assert!(args.iter().any(|a| a.contains("Use short answers.")));
            assert!(args.windows(2).any(|p| p[1] == id.to_string()
                && p[0]
                    == if harness == Harness::Codex {
                        "resume"
                    } else {
                        "--resume"
                    }));
            let effort = if harness == Harness::Codex {
                "model_reasoning_effort=\"high\""
            } else {
                "--effort=high"
            };
            assert!(args.iter().any(|a| a == effort));
        }
    }

    // Uses a signed-in Codex installation and sends only synthetic data.
    #[test]
    #[ignore = "requires a live Codex harness and network access"]
    fn live_motion_tool_and_followup() {
        live_conversation(Harness::Codex, "");
    }

    #[test]
    #[ignore = "requires a signed-in Claude Code CLI and network access"]
    fn live_claude_motion_tool_and_followup() {
        live_conversation(Harness::Claude, "sonnet");
    }

    fn live_conversation(harness: Harness, model: &str) {
        let home = env::temp_dir().join(format!("Motion Study {}", uuid::Uuid::new_v4()));
        let folder = home.join("library/abcd1234");
        std::fs::create_dir_all(&folder).unwrap();
        let marker = format!("test-{}", uuid::Uuid::new_v4().simple());
        std::fs::write(
            folder.join("clip.json"),
            json!({
                "id":"abcd1234", "title":marker, "duration_s":1.0, "frame_count":30,
                "fps":30.0, "has_3d":false, "model":{"label":"test"}
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(folder.join("motion.json"), "{}").unwrap();
        let chat = Chat::default();
        let first = run(
            &home,
            &chat,
            Question {
                agent: ChatAgent {
                    harness,
                    model: model.into(),
                    effort: "low".into(),
                    ..Default::default()
                },
                message: "Call list_motions and tell me the exact title of the only clip.".into(),
                thread_id: None,
                clip_id: None,
                time: 0.0,
            },
            |_| {},
        )
        .unwrap();
        assert!(first.text.contains(&marker), "{}", first.text);
        let second = run(
            &home,
            &chat,
            Question {
                agent: ChatAgent {
                    harness,
                    model: model.into(),
                    effort: "low".into(),
                    ..Default::default()
                },
                message: "Repeat the exact title you just gave and the current playhead time."
                    .into(),
                thread_id: Some(first.thread_id.parse().unwrap()),
                clip_id: Some("abcd1234".into()),
                time: 0.75,
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(second.thread_id, first.thread_id);
        assert!(
            second.text.contains(&marker) && second.text.contains("0.75"),
            "{}",
            second.text
        );
        std::fs::remove_dir_all(home).unwrap();
    }
}
