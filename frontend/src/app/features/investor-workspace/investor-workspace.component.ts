import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';

import {
  AgentResponse,
  HealthCheckDto,
  LiveConnectionState,
  LiveQueryTurn,
  OperatingMode,
  ScoredChunk,
  TraceReplayScenario,
} from '../../core';
import { AnswerPanelComponent } from './components/answer-panel/answer-panel.component';
import { CitationsCardComponent } from './components/citations-card/citations-card.component';
import { LiveQueryComposerComponent } from './components/live-query-composer/live-query-composer.component';
import { ScenarioSelectorComponent } from './components/scenario-selector/scenario-selector.component';

@Component({
  selector: 'app-investor-workspace',
  imports: [
    ScenarioSelectorComponent,
    LiveQueryComposerComponent,
    AnswerPanelComponent,
    CitationsCardComponent,
  ],
  templateUrl: './investor-workspace.component.html',
  styleUrl: './investor-workspace.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class InvestorWorkspaceComponent {
  readonly operatingMode = input.required<OperatingMode>();
  readonly scenarios = input.required<readonly TraceReplayScenario[]>();
  readonly selectedScenarioId = input<string | null>(null);
  readonly activeResponse = input<AgentResponse | null>(null);

  readonly liveConnection = input<LiveConnectionState>('idle');
  readonly liveHealth = input<HealthCheckDto | null>(null);
  readonly liveConnectionError = input<string | null>(null);
  readonly liveQueryError = input<string | null>(null);
  readonly isSubmittingQuery = input<boolean>(false);
  readonly liveTurns = input<readonly LiveQueryTurn[]>([]);
  readonly selectedLiveTurnId = input<string | null>(null);

  readonly scenarioSelected = output<string>();
  readonly inspectChunk = output<ScoredChunk>();
  readonly submitLiveQuery = output<{ readonly query: string; readonly topK: number }>();
  readonly retryLiveConnection = output<void>();
  readonly switchToReplay = output<void>();
  readonly selectLiveTurn = output<string>();
}
