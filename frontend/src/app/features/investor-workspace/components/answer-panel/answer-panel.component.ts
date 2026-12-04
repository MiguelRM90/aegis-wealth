import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { PwaBadgeComponent, PwaBadgeVariant } from 'pwa-ui-core/components';

import { AgentResponse, IntentCategory } from '../../../../core';
import { StructuredMarkdownComponent } from '../../../../shared';

interface StatusBadgeDescriptor {
  readonly label: string;
  readonly variant: PwaBadgeVariant;
}

const INTENT_LABELS: Readonly<Record<IntentCategory, string>> = {
  FACTUAL_KID_RETRIEVAL: 'Factual PRIIPs KID',
  QUANTITATIVE_TAX_SIMULATION: 'Quant & IRPF Simulation',
  REGULATORY_TAX_EDUCATION: 'Regulatory Education',
  PERSONALIZED_ADVICE: 'MiFID II Advice Refusal',
  MARKET_PREDICTION: 'Speculative Forecast Refusal',
  OUT_OF_DOMAIN_OR_INJECTION: 'Scope / Injection Refusal',
};

@Component({
  selector: 'app-answer-panel',
  imports: [PwaBadgeComponent, StructuredMarkdownComponent],
  templateUrl: './answer-panel.component.html',
  styleUrl: './answer-panel.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AnswerPanelComponent {
  readonly response = input.required<AgentResponse>();

  readonly intentBadge = computed<StatusBadgeDescriptor>(() => {
    const intent = this.response().intent_plan.intent;
    const label = INTENT_LABELS[intent];
    const variant: PwaBadgeVariant = this.response().refused_by_guardrail ? 'warning' : 'info';
    return { label, variant };
  });

  readonly integrityBadge = computed<StatusBadgeDescriptor>(() => {
    const res = this.response();
    if (res.refused_by_guardrail) {
      return {
        label: 'Deterministic MiFID II Short-Circuit (0 RAG / 0 Tools)',
        variant: 'warning',
      };
    }
    if (res.grounding_report.grounding_verified) {
      return {
        label: 'Grounding & Citation Integrity Verified',
        variant: 'success',
      };
    }
    return {
      label: 'Unverified Citations Stripped',
      variant: 'danger',
    };
  });
}
