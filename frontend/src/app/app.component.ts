import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  OnInit,
  computed,
  inject,
  viewChild,
} from '@angular/core';
import {
  PwaBadgeComponent,
  PwaModalComponent,
  PwaToastContainerComponent,
} from 'pwa-ui-core/components';
import { PwaToastService } from 'pwa-ui-core/services';

import { JsonObject, MobileWorkspacePane, OperatingMode, WorkspaceStoreService } from './core';
import { EngineeringInspectorComponent, InvestorWorkspaceComponent } from './features';
import { AppHeaderComponent, PayloadViewerComponent } from './shared';

@Component({
  selector: 'app-root',
  imports: [
    AppHeaderComponent,
    InvestorWorkspaceComponent,
    EngineeringInspectorComponent,
    PayloadViewerComponent,
    PwaBadgeComponent,
    PwaModalComponent,
    PwaToastContainerComponent,
  ],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppComponent implements OnInit {
  readonly store = inject(WorkspaceStoreService);
  private readonly toast = inject(PwaToastService);

  private readonly investorTabBtn = viewChild<ElementRef<HTMLButtonElement>>('investorTabBtn');
  private readonly inspectorTabBtn = viewChild<ElementRef<HTMLButtonElement>>('inspectorTabBtn');

  readonly otelRootAttributes = computed<JsonObject>(() => {
    const attrs = this.store.activeOtelTrace()?.attributes;
    if (!attrs) {
      return {};
    }
    return { ...attrs };
  });

  readonly formattedOtelJson = computed<string>(() => {
    const otel = this.store.activeOtelTrace();
    return otel ? JSON.stringify(otel, null, 2) : '{}';
  });

  ngOnInit(): void {
    void this.store.initialize();
  }

  onModeChanged(mode: OperatingMode): void {
    void this.store.setOperatingMode(mode);
  }

  onLiveQuerySubmit(event: { readonly query: string; readonly topK: number }): void {
    void this.store.submitLiveQuery(event.query, event.topK);
  }

  onRetryLiveConnection(): void {
    void this.store.probeLiveBackend();
  }

  onTablistKeydown(event: KeyboardEvent): void {
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      event.preventDefault();
      const nextPane: MobileWorkspacePane =
        this.store.mobilePane() === 'investor' ? 'inspector' : 'investor';
      this.activateMobilePane(nextPane, true);
    } else if (event.key === 'Home') {
      event.preventDefault();
      this.activateMobilePane('investor', true);
    } else if (event.key === 'End') {
      event.preventDefault();
      this.activateMobilePane('inspector', true);
    }
  }

  activateMobilePane(pane: MobileWorkspacePane, moveFocus = false): void {
    this.store.setMobilePane(pane);
    if (moveFocus) {
      const target =
        pane === 'investor'
          ? this.investorTabBtn()?.nativeElement
          : this.inspectorTabBtn()?.nativeElement;
      target?.focus();
    }
  }

  async copyOtelTrace(): Promise<void> {
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard) {
        await navigator.clipboard.writeText(this.formattedOtelJson());
        this.toast.success(
          'OpenTelemetry JSON Copied',
          'Copied canonical gen_ai.* trace payload to clipboard.',
        );
      } else {
        this.toast.info('Clipboard Unavailable', 'Select and copy the JSON block manually.');
      }
    } catch {
      this.toast.warning('Clipboard Blocked', 'Browser blocked automatic clipboard access.');
    }
  }
}
