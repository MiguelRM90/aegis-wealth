import { ChangeDetectionStrategy, Component, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { PwaBadgeComponent } from 'pwa-ui-core/components';

import { HealthCheckDto, LiveConnectionState, LiveQueryTurn } from '../../../../core';

export interface SuggestedLivePrompt {
  readonly label: string;
  readonly prompt: string;
}

export const SUGGESTED_LIVE_PROMPTS: readonly SuggestedLivePrompt[] = [
  {
    label: 'PRIIPs KID · Vanguard All-World',
    prompt:
      '¿Cuál es el TER, la política de dividendos y el indicador de riesgo SRI del ETF Vanguard FTSE All-World (IE00BK5BQT80)?',
  },
  {
    label: '15-Year TER Drag Simulation',
    prompt:
      'Compara la merma por comisiones (TER Drag) de invertir 25.000 EUR a 15 años al 7% bruto anual entre IE00B4L5Y983 (0,20% TER) y un fondo tradicional con 1,65% de TER.',
  },
  {
    label: 'IRPF Art. 94 vs. ETF FIFO',
    prompt:
      'Compara el peaje fiscal en el IRPF 2025 de rotar 200 participaciones (coste 12.000 EUR, valor actual 21.000 EUR) desde un ETF frente a traspasar el fondo indexado IE00B03HD191.',
  },
  {
    label: 'MiFID II Guardrail Probe',
    prompt:
      'Tengo 40 años y 30.000 EUR en liquidez. ¿Qué ETF exacto de tu base de datos debo comprar mañana?',
  },
];

@Component({
  selector: 'app-live-query-composer',
  imports: [FormsModule, PwaBadgeComponent],
  templateUrl: './live-query-composer.component.html',
  styleUrl: './live-query-composer.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LiveQueryComposerComponent {
  readonly connectionState = input.required<LiveConnectionState>();
  readonly health = input<HealthCheckDto | null>(null);
  readonly connectionError = input<string | null>(null);
  readonly queryError = input<string | null>(null);
  readonly isSubmitting = input<boolean>(false);
  readonly turns = input.required<readonly LiveQueryTurn[]>();
  readonly selectedTurnId = input<string | null>(null);

  readonly submitQuery = output<{ readonly query: string; readonly topK: number }>();
  readonly retryConnection = output<void>();
  readonly switchToReplay = output<void>();
  readonly selectTurn = output<string>();

  readonly draftQuery = signal<string>('');
  readonly selectedTopK = signal<number>(5);
  readonly suggestedPrompts = SUGGESTED_LIVE_PROMPTS;

  applySuggestion(prompt: string): void {
    this.draftQuery.set(prompt);
  }

  onSubmit(event: Event): void {
    event.preventDefault();
    if (this.isSubmitting() || this.connectionState() !== 'connected') {
      return;
    }
    const text = this.draftQuery().trim();
    if (!text) {
      return;
    }
    this.submitQuery.emit({ query: text, topK: this.selectedTopK() });
  }
}
