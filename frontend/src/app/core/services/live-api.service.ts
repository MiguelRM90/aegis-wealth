import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { firstValueFrom } from 'rxjs';

import {
  AgentExecutionTrace,
  AgentQueryRequestDto,
  AgentResponse,
  HealthCheckDto,
  OTelAttributeValue,
  OTelSpanExport,
  OTelTraceExport,
} from '../models';

export const DEFAULT_LOCAL_API_BASE_URL = 'http://127.0.0.1:8000';
const LOOPBACK_URL_PATTERN = /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i;

/**
 * Security guard ensuring the PWA never sends queries to non-loopback remote hosts (ADR-0003).
 */
export function normalizeLoopbackBaseUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  if (!LOOPBACK_URL_PATTERN.test(trimmed)) {
    throw new Error(
      'Security policy violation: Live mode only connects to local loopback URLs (http://127.0.0.1 or http://localhost).',
    );
  }
  return trimmed;
}

/**
 * Projects an `AgentExecutionTrace` into its canonical OpenTelemetry `gen_ai.*` dictionary.
 */
export function buildOtelTraceFromExecution(trace: AgentExecutionTrace): OTelTraceExport {
  const spans: OTelSpanExport[] = trace.spans.map((span) => {
    const attrs: Record<string, OTelAttributeValue> = {
      'gen_ai.system': trace.gen_ai_system,
      'gen_ai.operation.name': span.operation_name,
      'gen_ai.agent.step': span.step_name,
      'aegis.span.id': span.span_id,
      'aegis.span.latency_ms': span.latency_ms,
    };
    if (span.token_usage) {
      attrs['gen_ai.request.model'] = span.token_usage.model_name;
      attrs['gen_ai.usage.input_tokens'] = span.token_usage.input_tokens;
      attrs['gen_ai.usage.output_tokens'] = span.token_usage.output_tokens;
      attrs['gen_ai.usage.total_tokens'] = span.token_usage.total_tokens;
    }
    for (const [key, val] of Object.entries(span.attributes)) {
      attrs[key] = val;
    }
    return {
      span_id: span.span_id,
      name: span.step_name,
      latency_ms: span.latency_ms,
      attributes: attrs,
    };
  });

  return {
    trace_id: trace.trace_id,
    attributes: {
      'gen_ai.system': trace.gen_ai_system,
      'gen_ai.usage.input_tokens': trace.total_input_tokens,
      'gen_ai.usage.output_tokens': trace.total_output_tokens,
      'gen_ai.usage.total_tokens': trace.total_tokens,
      'aegis.trace.total_latency_ms': trace.total_latency_ms,
      'aegis.trace.theoretical_cost_usd': trace.theoretical_cost_usd,
      'aegis.trace.actual_billed_cost_usd': trace.actual_billed_cost_usd,
      'aegis.retrieval.chunk_count': trace.retrieved_chunks.length,
      'aegis.tools.call_count': trace.tool_calls.length,
    },
    spans,
  };
}

export function extractHttpErrorDetail(error: unknown): string {
  if (error instanceof HttpErrorResponse) {
    if (error.status === 0) {
      return 'Local FastAPI server is unreachable on 127.0.0.1:8000.';
    }
    const body: unknown = error.error;
    if (typeof body === 'object' && body !== null && 'detail' in body) {
      const detail = (body as { readonly detail: unknown }).detail;
      if (typeof detail === 'string' && detail.trim()) {
        return detail;
      }
    }
    return `HTTP ${error.status}: ${error.statusText || 'Request failed'}`;
  }
  return error instanceof Error ? error.message : 'Unexpected Live API error.';
}

@Injectable({ providedIn: 'root' })
export class LiveApiService {
  private readonly http = inject(HttpClient);

  async checkHealth(baseUrl = DEFAULT_LOCAL_API_BASE_URL): Promise<HealthCheckDto> {
    const safeBase = normalizeLoopbackBaseUrl(baseUrl);
    return firstValueFrom(this.http.get<HealthCheckDto>(`${safeBase}/api/v1/health`));
  }

  async queryAgent(
    payload: AgentQueryRequestDto,
    baseUrl = DEFAULT_LOCAL_API_BASE_URL,
  ): Promise<AgentResponse> {
    const safeBase = normalizeLoopbackBaseUrl(baseUrl);
    return firstValueFrom(
      this.http.post<AgentResponse>(`${safeBase}/api/v1/agent/query`, payload),
    );
  }
}
