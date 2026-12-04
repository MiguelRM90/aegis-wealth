import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { firstValueFrom } from 'rxjs';

import { TraceReplayCatalog } from '../models';

@Injectable({ providedIn: 'root' })
export class TraceCatalogService {
  private readonly http = inject(HttpClient);

  async loadStaticCatalog(): Promise<TraceReplayCatalog> {
    const catalog = await firstValueFrom(
      this.http.get<TraceReplayCatalog>('traces/trace_replay_catalog.json'),
    );
    if (!catalog || !Array.isArray(catalog.scenarios) || catalog.scenarios.length === 0) {
      throw new Error('Static Trace Replay catalog is empty or malformed.');
    }
    return catalog;
  }
}
