import type { ChatAgent, ChatModel } from './chatAgents';
import { Channel, invoke, convertFileSrc } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';

export interface Check {
  key: string;
  label: string;
  ok: boolean;
  detail: unknown;
}

export interface DoctorReport {
  ok: boolean;
  python: string;
  executable: string;
  library: string;
  checks: Check[];
}

export interface ProbeResult {
  ok: boolean;
  reason: string | null;
  message: string | null;
  warning: string | null;
  path: string;
  name: string;
  codec?: string;
  fps?: number;
  frame_count?: number;
  width?: number;
  height?: number;
  duration_s?: number;
  estimated_seconds?: number;
}

export interface ModelInfo {
  name: string;
  label: string;
  is_reconstruction: boolean;
}

export interface ClipSummary {
  id: string;
  title: string;
  source_name: string;
  source_path: string;
  created: string;
  duration_s: number;
  fps: number;
  frame_count: number;
  width: number;
  height: number;
  model: ModelInfo;
  has_3d: boolean;
  missing_person_frames: number;
  thumbnail?: string;
  source_exists?: boolean;
}

export interface Moment {
  clip_id: string;
  t: number;
  joints: string[];
  note: string;
  created?: number;
}

export interface MotionDoc {
  schema: string;
  producer: Record<string, unknown>;
  clip: { duration_s: number; fps: number; frame_count: number; image_size: [number, number] };
  coords: Record<string, string | number>;
  skeleton: { joints: string[]; head: string; edges: [string, string][] };
  limits: string[];
  t: number[];
  position: Record<string, ([number, number, number] | null)[]>;
  image_2d: Record<string, ([number, number] | null)[]>;
}

export interface LoadedClip {
  summary: ClipSummary;
  motion: MotionDoc;
  moments: Moment[];
  source_exists: boolean;
  video_url?: string | null;
}

export interface AgentSetup {
  json: unknown;
  claude_code: string;
  codex: string;
}

export type EngineEvent =
  | { event: 'probe' }
  | { event: 'clip'; clip_id: string }
  | { event: 'stage'; stage: string; state: 'active' | 'done' | 'skipped'; note?: string; model?: string; total?: number }
  | { event: 'progress'; stage: string; frame: number; total: number; eta_s: number | null; elapsed_s: number;
      preview: [number, number][] | null; image_size: [number, number] }
  | { event: 'done'; clip_id: string; has_3d: boolean; elapsed_s: number }
  | { event: 'error'; code: string; message: string }
  | { event: 'cancelled' };

export interface ChatQuestion {
  agent: ChatAgent;
  message: string;
  threadId: string | null;
  clipId: string | null;
  time: number;
}

export const api = {
  codexChatModels: () => invoke<ChatModel[]>('codex_chat_models'),
  sendChat(question: ChatQuestion, onprogress: (status: string) => void) {
    const progress = new Channel<string>();
    progress.onmessage = onprogress;
    return invoke<{ threadId: string; text: string }>('send_chat', { question, progress });
  },
  stopChat: () => invoke<void>('stop_chat'),
  doctor: () => invoke<DoctorReport>('doctor'),
  installCommand: () => invoke<string>('install_command'),
  probe: (path: string) => invoke<ProbeResult>('probe_video', { path }),
  start: (path: string) => invoke<void>('start_processing', { path }),
  cancel: () => invoke<void>('cancel_processing'),
  listClips: () => invoke<ClipSummary[]>('list_clips'),
  loadClip: (clipId: string) => invoke<LoadedClip>('load_clip', { clipId }),
  clearMoments: (clipId: string) => invoke<void>('clear_moments', { clipId }),
  exportMotion: (clipId: string, destination: string) => invoke<void>('export_motion', { clipId, destination }),
  agentSetup: () => invoke<AgentSetup>('agent_setup'),
  openAgentInstaller: (client: 'claude-desktop' | 'cursor') => invoke('agent_setup', { client }),
};

export const onEngine = (handler: (e: EngineEvent) => void): Promise<UnlistenFn> =>
  listen<EngineEvent>('engine', (event) => handler(event.payload));

export const onAgentMoment = (handler: (m: Moment) => void): Promise<UnlistenFn> =>
  listen<Moment>('agent-moment', (event) => handler(event.payload));

export const fileUrl = (path: string) => convertFileSrc(path);

export const ACCEPTED_EXTENSIONS = ['mp4', 'mov', 'm4v'];
