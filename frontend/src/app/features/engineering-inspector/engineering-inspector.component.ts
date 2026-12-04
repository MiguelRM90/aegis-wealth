import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';

import { AgentResponse, ScoredChunk, StepTelemetrySpan } from '../../core';
import { HybridRetrievalCardComponent } from './components/hybrid-retrieval-card/hybrid-retrieval-card.component';
import { StateMachineGraphComponent } from './components/state-machine-graph/state-machine-graph.component';
import { TelemetryKpiStripComponent } from './components/telemetry-kpi-strip/telemetry-kpi-strip.component';
import { ToolCallsCardComponent } from './components/tool-calls-card/tool-calls-card.component';

@Component({
  selector: 'app-engineering-inspector',
  imports: [
    TelemetryKpiStripComponent,
    StateMachineGraphComponent,
    HybridRetrievalCardComponent,
    ToolCallsCardComponent,
  ],
  templateUrl: './engineering-inspector.component.html',
  styleUrl: './engineering-inspector.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class EngineeringInspectorComponent {
  readonly response = input.required<AgentResponse>();
  readonly selectedSpan = input<StepTelemetrySpan | null>(null);

  readonly spanSelected = output<string>();
  readonly inspectChunk = output<ScoredChunk>();
  readonly inspectOtel = output<void>();
}
