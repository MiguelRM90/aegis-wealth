import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { PwaBadgeComponent, PwaBadgeVariant, PwaKpiCardComponent } from 'pwa-ui-core/components';

import { AgentExecutionTrace, DecimalString, compareLexicalDecimals } from '../../../../core';
import { DecimalDisplayPipe } from '../../../../shared';

export const LATENCY_SLO_CEILING_MS = 8000.0;
export const UNIT_COST_SLO_CEILING_USD: DecimalString = '0.003000';

export interface KpiSloBadgeState {
  readonly label: string;
  readonly variant: PwaBadgeVariant;
}

export function evaluateLatencySloBadge(totalLatencyMs: number): KpiSloBadgeState {
  if (totalLatencyMs <= LATENCY_SLO_CEILING_MS) {
    return { label: 'SLO <= 8s', variant: 'success' };
  }
  return { label: 'Throttled > 8s', variant: 'warning' };
}

export function evaluateUnitCostSloBadge(theoreticalCostUsd: DecimalString): KpiSloBadgeState {
  if (compareLexicalDecimals(theoreticalCostUsd, UNIT_COST_SLO_CEILING_USD) < 0) {
    return { label: 'SLO < $0.003', variant: 'success' };
  }
  return { label: 'Over $0.003 Cap', variant: 'warning' };
}

@Component({
  selector: 'app-telemetry-kpi-strip',
  imports: [PwaKpiCardComponent, PwaBadgeComponent, DecimalDisplayPipe],
  templateUrl: './telemetry-kpi-strip.component.html',
  styleUrl: './telemetry-kpi-strip.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TelemetryKpiStripComponent {
  readonly trace = input.required<AgentExecutionTrace>();
  readonly groundingVerified = input.required<boolean>();
  readonly refusedByGuardrail = input.required<boolean>();

  readonly formattedLatency = computed<string>(() => this.trace().total_latency_ms.toFixed(1));

  readonly latencySloBadge = computed<KpiSloBadgeState>(() =>
    evaluateLatencySloBadge(this.trace().total_latency_ms),
  );

  readonly unitCostSloBadge = computed<KpiSloBadgeState>(() =>
    evaluateUnitCostSloBadge(this.trace().theoretical_cost_usd),
  );

  readonly tokenDescription = computed<string>(() => {
    const t = this.trace();
    return `${t.total_input_tokens} in · ${t.total_output_tokens} out`;
  });

  readonly guardrailStatusValue = computed<string>(() => {
    if (this.refusedByGuardrail()) {
      return 'SHORT-CIRCUIT';
    }
    return this.groundingVerified() ? 'VERIFIED' : 'STRIPPED';
  });

  readonly guardrailVariant = computed<PwaBadgeVariant>(() => {
    if (this.refusedByGuardrail()) {
      return 'warning';
    }
    return this.groundingVerified() ? 'success' : 'danger';
  });

  readonly pipelineFootprint = computed<string>(() => {
    const t = this.trace();
    return `${t.retrieved_chunks.length} KID chunk(s) · ${t.tool_calls.length} Decimal tool(s)`;
  });
}
