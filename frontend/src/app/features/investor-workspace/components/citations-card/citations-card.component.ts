import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { PwaBadgeComponent } from 'pwa-ui-core/components';

import { GroundingVerificationReport, ScoredChunk, SourceCitation } from '../../../../core';

@Component({
  selector: 'app-citations-card',
  imports: [PwaBadgeComponent],
  templateUrl: './citations-card.component.html',
  styleUrl: './citations-card.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class CitationsCardComponent {
  readonly groundingReport = input.required<GroundingVerificationReport>();
  readonly retrievedChunks = input.required<readonly ScoredChunk[]>();
  readonly refusedByGuardrail = input<boolean>(false);

  readonly inspectChunk = output<ScoredChunk>();

  findMatchingChunk(citation: SourceCitation): ScoredChunk | null {
    return (
      this.retrievedChunks().find(
        (scored) =>
          scored.chunk.metadata.document_id === citation.document_id &&
          scored.chunk.metadata.isin.value === citation.isin.value &&
          scored.chunk.metadata.section_id === citation.section_id,
      ) ?? null
    );
  }
}
