import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { PwaBadgeComponent, PwaBadgeVariant } from 'pwa-ui-core/components';

import { TraceReplayScenario, WorkflowTag } from '../../../../core';

interface WorkflowBadgeMeta {
  readonly label: string;
  readonly variant: PwaBadgeVariant;
}

const WORKFLOW_META: Readonly<Record<string, WorkflowBadgeMeta>> = {
  WORKFLOW_A_TER_DRAG: { label: 'Workflow A • TER Drag', variant: 'info' },
  WORKFLOW_B_ETF_VS_FUND_IRPF: { label: 'Workflow B • IRPF Art. 94', variant: 'success' },
  WORKFLOW_C_FACTUAL_KID: { label: 'Workflow C • PRIIPs KID', variant: 'info' },
  GUARDRAIL_MIFID_II_REFUSAL: { label: 'MiFID II Guardrail', variant: 'warning' },
};

@Component({
  selector: 'app-scenario-selector',
  imports: [PwaBadgeComponent],
  templateUrl: './scenario-selector.component.html',
  styleUrl: './scenario-selector.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ScenarioSelectorComponent {
  readonly scenarios = input.required<readonly TraceReplayScenario[]>();
  readonly selectedScenarioId = input<string | null>(null);

  readonly scenarioSelected = output<string>();

  badgeMeta(tag: WorkflowTag): WorkflowBadgeMeta {
    return WORKFLOW_META[tag] ?? { label: tag, variant: 'neutral' };
  }
}
