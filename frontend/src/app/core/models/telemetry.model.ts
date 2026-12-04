import { AgentStateNode, IsinDto, JsonObject, TokenUsage } from './agent-response.model';
import { DecimalString } from './decimal.model';

export type GenAIOperationName =
  | 'chat'
  | 'retrieval'
  | 'execute_tool'
  | 'guardrail'
  | 'verification'
  | 'cache';

export type OTelAttributeValue = string | number | boolean;

export interface RetrievedChunkTelemetry {
  readonly chunk_id: string;
  readonly document_id: string;
  readonly isin: IsinDto;
  readonly section_id: string;
  readonly section_heading: string;
  readonly page_number: number;
  readonly bm25_score: number;
  readonly vector_score: number;
  readonly rrf_score: number;
  readonly bm25_rank: number | null;
  readonly vector_rank: number | null;
}

export interface ToolCallTelemetry {
  readonly tool_name: string;
  readonly normalized_arguments: JsonObject;
  readonly serialized_output: JsonObject;
  readonly latency_ms: number;
}

export interface StepTelemetrySpan {
  readonly span_id: string;
  readonly step_name: AgentStateNode | string;
  readonly operation_name: GenAIOperationName;
  readonly latency_ms: number;
  readonly token_usage: TokenUsage | null;
  readonly attributes: Readonly<Record<string, OTelAttributeValue>>;
}

export interface AgentExecutionTrace {
  readonly trace_id: string;
  readonly gen_ai_system: string;
  readonly spans: readonly StepTelemetrySpan[];
  readonly retrieved_chunks: readonly RetrievedChunkTelemetry[];
  readonly tool_calls: readonly ToolCallTelemetry[];
  readonly total_latency_ms: number;
  readonly total_input_tokens: number;
  readonly total_output_tokens: number;
  readonly total_tokens: number;
  readonly theoretical_cost_usd: DecimalString;
  readonly actual_billed_cost_usd: DecimalString;
}

export interface OTelSpanExport {
  readonly span_id: string;
  readonly name: string;
  readonly latency_ms: number;
  readonly attributes: Readonly<Record<string, OTelAttributeValue>>;
}

export interface OTelTraceExport {
  readonly trace_id: string;
  readonly attributes: Readonly<Record<string, OTelAttributeValue>>;
  readonly spans: readonly OTelSpanExport[];
}
