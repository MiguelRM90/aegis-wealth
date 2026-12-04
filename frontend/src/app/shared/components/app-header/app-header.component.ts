import {
  ChangeDetectionStrategy,
  Component,
  computed,
  inject,
  input,
  output,
} from '@angular/core';
import { PwaBadgeComponent, PwaBadgeVariant, PwaHeaderComponent } from 'pwa-ui-core/components';
import { ThemeService } from 'pwa-ui-core/services';

import { HealthCheckDto, LiveConnectionState, OperatingMode } from '../../../core';

@Component({
  selector: 'app-header',
  imports: [PwaHeaderComponent, PwaBadgeComponent],
  templateUrl: './app-header.component.html',
  styleUrl: './app-header.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppHeaderComponent {
  readonly theme = inject(ThemeService);

  readonly operatingMode = input.required<OperatingMode>();
  readonly liveConnection = input<LiveConnectionState>('idle');
  readonly liveHealth = input<HealthCheckDto | null>(null);
  readonly traceId = input<string | null>(null);

  readonly modeChanged = output<OperatingMode>();
  readonly inspectOtel = output<void>();

  readonly statusBadge = computed<{ readonly label: string; readonly variant: PwaBadgeVariant }>(
    () => {
      if (this.operatingMode() === 'replay') {
        return { label: 'Static Offline Ready', variant: 'info' };
      }

      const conn = this.liveConnection();
      if (conn === 'checking') {
        return { label: 'Probing 127.0.0.1:8000...', variant: 'info' };
      }
      if (conn === 'connected') {
        const health = this.liveHealth();
        if (health?.runtime_mode === 'live_gemini') {
          return { label: `Gemini Live · ${health.active_model}`, variant: 'success' };
        }
        return { label: 'Local Sandbox Connected', variant: 'warning' };
      }
      if (conn === 'unreachable') {
        return { label: 'Local Backend Offline', variant: 'danger' };
      }
      return { label: 'Live Local Mode', variant: 'neutral' };
    },
  );
}
