import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';
import { PwaBadgeComponent, PwaBadgeVariant } from 'pwa-ui-core/components';

import {
  AgentExecutionTrace,
  AgentStateNode,
  JsonObject,
  StepTelemetrySpan,
} from '../../../../core';
import { PayloadViewerComponent } from '../../../../shared';

interface CanonicalGraphNode {
  readonly id: AgentStateNode;
  readonly shortTitle: string;
  readonly roleSummary: string;
}

export interface RenderedGraphNode {
  readonly id: AgentStateNode;
  readonly shortTitle: string;
  readonly roleSummary: string;
  readonly status: 'visited' | 'short-circuit' | 'bypassed';
  readonly visitOrder: number | null;
  readonly span: StepTelemetrySpan | null;
  readonly badgeVariant: PwaBadgeVariant;
  readonly badgeLabel: string;
}

const CANONICAL_DAG_NODES: readonly CanonicalGraphNode[] = [
  {
    id: 'INTENT_CLASSIFICATION_AND_GUARDRAIL',
    shortTitle: 'Intent & Guardrail Classifier',
    roleSummary: 'Constrained Pydantic enum + query rewrite',
  },
  {
    id: 'COMPLIANCE_SHORT_CIRCUIT',
    shortTitle: 'MiFID II Short-Circuit Gate',
    roleSummary: 'Deterministic Python refusal (0 RAG / 0 Tools)',
  },
  {
    id: 'HYBRID_RETRIEVAL',
    shortTitle: 'Hybrid RAG Retrieval',
    roleSummary: 'SQLite FTS5 (BM25) + sqlite-vec + RRF (k=60)',
  },
  {
    id: 'DETERMINISTIC_TOOL_EXECUTION',
    shortTitle: 'In-Process ToolRegistry',
    roleSummary: 'Exact base-10 Decimal quant & IRPF engines',
  },
  {
    id: 'STRUCTURED_ANSWER_SYNTHESIS',
    shortTitle: 'Grounded Answer Synthesis',
    roleSummary: 'Structured draft strictly bound to context',
  },
  {
    id: 'CITATION_AND_GROUNDING_VERIFICATION',
    shortTitle: 'Citation Integrity Verifier',
    roleSummary: 'Pure Python referential check against chunks',
  },
];

export function projectStateMachineGraph(
  visitedStates: readonly AgentStateNode[],
  spans: readonly StepTelemetrySpan[],
): readonly RenderedGraphNode[] {
  const baseList: CanonicalGraphNode[] = visitedStates.includes('SEMANTIC_CACHE_HIT')
    ? [
        {
          id: 'SEMANTIC_CACHE_HIT',
          shortTitle: 'Entity-Guarded Semantic Cache',
          roleSummary: 'Exact ISIN/Decimal signature + cosine hit',
        },
        ...CANONICAL_DAG_NODES,
      ]
    : [...CANONICAL_DAG_NODES];

  return baseList.map((node) => {
    const visitIdx = visitedStates.indexOf(node.id);
    const isVisited = visitIdx !== -1;
    const span = spans.find((s) => s.step_name === node.id) ?? null;

    if (!isVisited) {
      return {
        ...node,
        status: 'bypassed',
        visitOrder: null,
        span: null,
        badgeVariant: 'neutral',
        badgeLabel: 'Bypassed',
      };
    }

    if (node.id === 'COMPLIANCE_SHORT_CIRCUIT') {
      return {
        ...node,
        status: 'short-circuit',
        visitOrder: visitIdx + 1,
        span,
        badgeVariant: 'warning',
        badgeLabel: `Step ${visitIdx + 1} · Halted`,
      };
    }

    return {
      ...node,
      status: 'visited',
      visitOrder: visitIdx + 1,
      span,
      badgeVariant: 'success',
      badgeLabel: `Step ${visitIdx + 1} · Executed`,
    };
  });
}

export function buildSpanInspectorPayload(span: StepTelemetrySpan | null): JsonObject {
  if (!span) {
    return {};
  }
  const result: Record<string, string | number | boolean> = {
    'gen_ai.operation.name': span.operation_name,
    'aegis.span.latency_ms': span.latency_ms,
  };
  if (span.token_usage) {
    result['gen_ai.request.model'] = span.token_usage.model_name;
    result['gen_ai.usage.input_tokens'] = span.token_usage.input_tokens;
    result['gen_ai.usage.output_tokens'] = span.token_usage.output_tokens;
    result['gen_ai.usage.total_tokens'] = span.token_usage.total_tokens;
  }
  for (const [key, value] of Object.entries(span.attributes)) {
    result[key] = value;
  }
  return result;
}

@Component({
  selector: 'app-state-machine-graph',
  imports: [PwaBadgeComponent, PayloadViewerComponent],
  templateUrl: './state-machine-graph.component.html',
  styleUrl: './state-machine-graph.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StateMachineGraphComponent {
  readonly visitedStates = input.required<readonly AgentStateNode[]>();
  readonly trace = input.required<AgentExecutionTrace>();
  readonly selectedSpan = input<StepTelemetrySpan | null>(null);

  readonly spanSelected = output<string>();

  readonly graphNodes = computed<readonly RenderedGraphNode[]>(() =>
    projectStateMachineGraph(this.visitedStates(), this.trace().spans),
  );

  readonly selectedSpanAttributes = computed<JsonObject>(() =>
    buildSpanInspectorPayload(this.selectedSpan()),
  );
}
