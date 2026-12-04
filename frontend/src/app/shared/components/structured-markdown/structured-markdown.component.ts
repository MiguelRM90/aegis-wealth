import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

export type InlineLeafRun =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'code'; readonly text: string }
  | { readonly kind: 'italic'; readonly text: string };

export type InlineRun =
  | InlineLeafRun
  | { readonly kind: 'bold'; readonly children: readonly InlineLeafRun[] };

export type MarkdownBlock =
  | { readonly kind: 'paragraph'; readonly runs: readonly InlineRun[] }
  | { readonly kind: 'bullet-list'; readonly items: readonly (readonly InlineRun[])[] };

const LEAF_TOKEN_PATTERN = /(`[^`]+`|\*[^*]+\*)/g;
const INLINE_TOKEN_PATTERN = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;

export function parseLeafRuns(segment: string): readonly InlineLeafRun[] {
  if (!segment) {
    return [];
  }

  const runs: InlineLeafRun[] = [];
  let cursor = 0;

  for (const match of segment.matchAll(LEAF_TOKEN_PATTERN)) {
    const index = match.index ?? 0;
    if (index > cursor) {
      runs.push({ kind: 'text', text: segment.slice(cursor, index) });
    }
    const token = match[0];
    if (token.startsWith('`') && token.endsWith('`')) {
      runs.push({ kind: 'code', text: token.slice(1, -1) });
    } else if (token.startsWith('*') && token.endsWith('*')) {
      runs.push({ kind: 'italic', text: token.slice(1, -1) });
    }
    cursor = index + token.length;
  }

  if (cursor < segment.length) {
    runs.push({ kind: 'text', text: segment.slice(cursor) });
  }

  return runs;
}

export function parseInlineRuns(line: string): readonly InlineRun[] {
  if (!line) {
    return [];
  }

  const runs: InlineRun[] = [];
  let cursor = 0;

  for (const match of line.matchAll(INLINE_TOKEN_PATTERN)) {
    const index = match.index ?? 0;
    if (index > cursor) {
      runs.push({ kind: 'text', text: line.slice(cursor, index) });
    }

    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      runs.push({
        kind: 'bold',
        children: parseLeafRuns(token.slice(2, -2)),
      });
    } else if (token.startsWith('`') && token.endsWith('`')) {
      runs.push({ kind: 'code', text: token.slice(1, -1) });
    } else if (token.startsWith('*') && token.endsWith('*')) {
      runs.push({ kind: 'italic', text: token.slice(1, -1) });
    }

    cursor = index + token.length;
  }

  if (cursor < line.length) {
    runs.push({ kind: 'text', text: line.slice(cursor) });
  }

  return runs;
}

export function parseStructuredMarkdown(raw: string): readonly MarkdownBlock[] {
  const normalized = raw.replace(/\r\n/g, '\n').trim();
  if (!normalized) {
    return [];
  }

  const blocks: MarkdownBlock[] = [];
  const lines = normalized.split('\n');
  let paragraphBuffer: string[] = [];
  let listBuffer: (readonly InlineRun[])[] = [];

  const flushParagraph = (): void => {
    if (paragraphBuffer.length > 0) {
      blocks.push({
        kind: 'paragraph',
        runs: parseInlineRuns(paragraphBuffer.join(' ')),
      });
      paragraphBuffer = [];
    }
  };

  const flushList = (): void => {
    if (listBuffer.length > 0) {
      blocks.push({
        kind: 'bullet-list',
        items: listBuffer,
      });
      listBuffer = [];
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    if (trimmed.startsWith('- ')) {
      flushParagraph();
      listBuffer.push(parseInlineRuns(trimmed.slice(2).trim()));
    } else {
      flushList();
      paragraphBuffer.push(trimmed);
    }
  }

  flushParagraph();
  flushList();

  return blocks;
}

@Component({
  selector: 'app-structured-markdown',
  templateUrl: './structured-markdown.component.html',
  styleUrl: './structured-markdown.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StructuredMarkdownComponent {
  readonly content = input.required<string>();

  readonly blocks = computed<readonly MarkdownBlock[]>(() =>
    parseStructuredMarkdown(this.content()),
  );
}
