import { ChangeDetectionStrategy, Component, input } from '@angular/core';
import { PwaBadgeComponent } from 'pwa-ui-core/components';

import { ToolCallTelemetry } from '../../../../core';
import { PayloadViewerComponent } from '../../../../shared';

@Component({
  selector: 'app-tool-calls-card',
  imports: [PwaBadgeComponent, PayloadViewerComponent],
  templateUrl: './tool-calls-card.component.html',
  styleUrl: './tool-calls-card.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ToolCallsCardComponent {
  readonly toolCalls = input.required<readonly ToolCallTelemetry[]>();
  readonly refusedByGuardrail = input<boolean>(false);
}
