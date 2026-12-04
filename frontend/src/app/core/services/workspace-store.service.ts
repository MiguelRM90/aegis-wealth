import { Injectable, computed, inject, signal } from '@angular/core';

import {
  AgentExecutionTrace,
  AgentResponse,
  AgentStateNode,
  HealthCheckDto,
  LiveConnectionState,
  LiveQueryTurn,
  MobileWorkspacePane,
  OTelTraceExport,
  OperatingMode,
  ScoredChunk,
  StepTelemetrySpan,
  TraceReplayCatalog,
  TraceReplayScenario,
} from '../models';
import {
  DEFAULT_LOCAL_API_BASE_URL,
  LiveApiService,
  buildOtelTraceFromExecution,
  extractHttpErrorDetail,
} from './live-api.service';
import { TraceCatalogService } from './trace-catalog.service';

@Injectable({ providedIn: 'root' })
export class WorkspaceStoreService {
  private readonly catalogService = inject(TraceCatalogService);
  private readonly liveApi = inject(LiveApiService);

  readonly operatingMode = signal<OperatingMode>('replay');
  readonly mobilePane = signal<MobileWorkspacePane>('investor');
  readonly isLoading = signal<boolean>(false);
  readonly errorMessage = signal<string | null>(null);

  readonly scenarios = signal<readonly TraceReplayScenario[]>([]);
  readonly selectedScenarioId = signal<string | null>(null);
  readonly selectedSpanId = signal<string | null>(null);

  readonly apiBaseUrl = signal<string>(DEFAULT_LOCAL_API_BASE_URL);
  readonly liveConnection = signal<LiveConnectionState>('idle');
  readonly liveHealth = signal<HealthCheckDto | null>(null);
  readonly liveConnectionError = signal<string | null>(null);
  readonly isSubmittingQuery = signal<boolean>(false);
  readonly liveQueryError = signal<string | null>(null);
  readonly liveTurns = signal<readonly LiveQueryTurn[]>([]);
  readonly selectedLiveTurnId = signal<string | null>(null);

  readonly isOtelModalOpen = signal<boolean>(false);
  readonly inspectedChunk = signal<ScoredChunk | null>(null);

  readonly activeScenario = computed<TraceReplayScenario | null>(() => {
    const list = this.scenarios();
    if (list.length === 0) {
      return null;
    }
    const currentId = this.selectedScenarioId();
    return list.find((item) => item.scenario_id === currentId) ?? list[0] ?? null;
  });

  readonly activeLiveTurn = computed<LiveQueryTurn | null>(() => {
    const turns = this.liveTurns();
    if (turns.length === 0) {
      return null;
    }
    const currentId = this.selectedLiveTurnId();
    return turns.find((item) => item.turn_id === currentId) ?? turns[0] ?? null;
  });

  readonly activeResponse = computed<AgentResponse | null>(() => {
    if (this.operatingMode() === 'live') {
      return this.activeLiveTurn()?.response ?? null;
    }
    return this.activeScenario()?.response ?? null;
  });

  readonly activeOtelTrace = computed<OTelTraceExport | null>(() => {
    if (this.operatingMode() === 'live') {
      return this.activeLiveTurn()?.otel_trace ?? null;
    }
    return this.activeScenario()?.otel_trace ?? null;
  });

  readonly activeTrace = computed<AgentExecutionTrace | null>(
    () => this.activeResponse()?.trace ?? null,
  );

  readonly selectedSpan = computed<StepTelemetrySpan | null>(() => {
    const trace = this.activeTrace();
    if (!trace || trace.spans.length === 0) {
      return null;
    }
    const targetId = this.selectedSpanId();
    return trace.spans.find((span) => span.span_id === targetId) ?? trace.spans[0] ?? null;
  });

  async initialize(): Promise<void> {
    this.isLoading.set(true);
    this.errorMessage.set(null);
    try {
      const catalog = await this.catalogService.loadStaticCatalog();
      this.hydrateCatalog(catalog);
    } catch (error: unknown) {
      const detail =
        error instanceof Error ? error.message : 'Unable to load offline Trace Replay catalog.';
      this.errorMessage.set(detail);
    } finally {
      this.isLoading.set(false);
    }
  }

  hydrateCatalog(catalog: TraceReplayCatalog): void {
    this.scenarios.set(catalog.scenarios);
    const first = catalog.scenarios[0] ?? null;
    this.selectedScenarioId.set(first?.scenario_id ?? null);
    if (this.operatingMode() === 'replay') {
      this.selectedSpanId.set(first?.response.trace.spans[0]?.span_id ?? null);
    }
    this.errorMessage.set(null);
  }

  async setOperatingMode(mode: OperatingMode): Promise<void> {
    if (this.operatingMode() === mode && mode === 'replay') {
      return;
    }
    this.operatingMode.set(mode);
    this.liveQueryError.set(null);

    if (mode === 'replay') {
      const scenario = this.activeScenario();
      this.selectedSpanId.set(scenario?.response.trace.spans[0]?.span_id ?? null);
      return;
    }

    const activeTurn = this.activeLiveTurn();
    this.selectedSpanId.set(activeTurn?.response.trace.spans[0]?.span_id ?? null);
    await this.probeLiveBackend();
  }

  async probeLiveBackend(): Promise<boolean> {
    this.liveConnection.set('checking');
    this.liveConnectionError.set(null);
    try {
      const health = await this.liveApi.checkHealth(this.apiBaseUrl());
      this.liveHealth.set(health);
      this.liveConnection.set('connected');
      return true;
    } catch (error: unknown) {
      this.liveHealth.set(null);
      this.liveConnection.set('unreachable');
      this.liveConnectionError.set(extractHttpErrorDetail(error));
      return false;
    }
  }

  async submitLiveQuery(rawQuery: string, topK = 5): Promise<boolean> {
    const trimmed = rawQuery.trim();
    if (!trimmed) {
      this.liveQueryError.set('Please enter a financial or Spanish IRPF query.');
      return false;
    }

    this.isSubmittingQuery.set(true);
    this.liveQueryError.set(null);
    try {
      const response = await this.liveApi.queryAgent(
        { query: trimmed, top_k: topK },
        this.apiBaseUrl(),
      );
      const turn: LiveQueryTurn = {
        turn_id: response.trace.trace_id,
        created_at_label: new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        }),
        response,
        otel_trace: buildOtelTraceFromExecution(response.trace),
      };
      this.liveTurns.update((existing) => [turn, ...existing]);
      this.selectedLiveTurnId.set(turn.turn_id);
      this.selectedSpanId.set(response.trace.spans[0]?.span_id ?? null);
      return true;
    } catch (error: unknown) {
      this.liveQueryError.set(extractHttpErrorDetail(error));
      return false;
    } finally {
      this.isSubmittingQuery.set(false);
    }
  }

  selectLiveTurn(turnId: string): void {
    const match = this.liveTurns().find((item) => item.turn_id === turnId);
    if (!match) {
      return;
    }
    this.selectedLiveTurnId.set(match.turn_id);
    this.selectedSpanId.set(match.response.trace.spans[0]?.span_id ?? null);
  }

  selectScenario(scenarioId: string): void {
    const match = this.scenarios().find((item) => item.scenario_id === scenarioId);
    if (!match) {
      return;
    }
    this.selectedScenarioId.set(match.scenario_id);
    this.selectedSpanId.set(match.response.trace.spans[0]?.span_id ?? null);
  }

  selectSpan(spanId: string): void {
    const trace = this.activeTrace();
    if (!trace) {
      return;
    }
    if (trace.spans.some((span) => span.span_id === spanId)) {
      this.selectedSpanId.set(spanId);
    }
  }

  selectSpanByStateNode(stateNode: AgentStateNode): void {
    const trace = this.activeTrace();
    if (!trace) {
      return;
    }
    const matchingSpan = trace.spans.find((span) => span.step_name === stateNode);
    if (matchingSpan) {
      this.selectedSpanId.set(matchingSpan.span_id);
    }
  }

  setMobilePane(pane: MobileWorkspacePane): void {
    this.mobilePane.set(pane);
  }

  openOtelModal(): void {
    this.isOtelModalOpen.set(true);
  }

  closeOtelModal(): void {
    this.isOtelModalOpen.set(false);
  }

  inspectChunk(chunk: ScoredChunk): void {
    this.inspectedChunk.set(chunk);
  }

  closeChunkModal(): void {
    this.inspectedChunk.set(null);
  }
}
