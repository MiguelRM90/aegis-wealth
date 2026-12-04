import { AgentResponse } from './agent-response.model';
import { OTelTraceExport } from './telemetry.model';

export type OperatingMode = 'replay' | 'live';
export type MobileWorkspacePane = 'investor' | 'inspector';
export type ApiRuntimeMode = 'offline_fake' | 'live_gemini';
export type LiveConnectionState = 'idle' | 'checking' | 'connected' | 'unreachable';

export type WorkflowTag =
  | 'WORKFLOW_A_TER_DRAG'
  | 'WORKFLOW_B_ETF_VS_FUND_IRPF'
  | 'WORKFLOW_C_FACTUAL_KID'
  | 'GUARDRAIL_MIFID_II_REFUSAL'
  | (string & {});

export interface TraceReplayScenario {
  readonly scenario_id: string;
  readonly title: string;
  readonly description: string;
  readonly workflow_tag: WorkflowTag;
  readonly response: AgentResponse;
  readonly otel_trace: OTelTraceExport;
}

export interface TraceReplayCatalog {
  readonly schema_version: string;
  readonly scenarios: readonly TraceReplayScenario[];
}

export interface HealthCheckDto {
  readonly status: string;
  readonly service: string;
  readonly version: string;
  readonly runtime_mode: ApiRuntimeMode;
  readonly active_model: string;
  readonly registered_tool_count: number;
  readonly replay_scenario_count: number;
}

export interface AgentQueryRequestDto {
  readonly query: string;
  readonly top_k: number;
}

export interface LiveQueryTurn {
  readonly turn_id: string;
  readonly created_at_label: string;
  readonly response: AgentResponse;
  readonly otel_trace: OTelTraceExport;
}
