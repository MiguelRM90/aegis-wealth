import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { PwaBadgeComponent } from 'pwa-ui-core/components';

import { ScoredChunk } from '../../../../core';

@Component({
  selector: 'app-hybrid-retrieval-card',
  imports: [PwaBadgeComponent],
  templateUrl: './hybrid-retrieval-card.component.html',
  styleUrl: './hybrid-retrieval-card.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HybridRetrievalCardComponent {
  readonly chunks = input.required<readonly ScoredChunk[]>();
  readonly isinFilter = input<string | null>(null);

  readonly inspectChunk = output<ScoredChunk>();

  formatScore(score: number, digits = 4): string {
    return score.toFixed(digits);
  }
}
