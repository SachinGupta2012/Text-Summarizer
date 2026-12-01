'use client';

import { useState } from 'react';

import type { SummaryApiError, SummaryResponse } from '@/lib/summaries';

import { Icon } from './icons';

const LENGTH_LABELS = {
  1: 'Very Short',
  2: 'Short',
  3: 'Balanced',
  4: 'Detailed',
  5: 'Comprehensive',
} as const;

type ResultPanelProps = {
  result: SummaryResponse | null;
  error: SummaryApiError | null;
  isSubmitting: boolean;
  onDismissError: () => void;
  onRetry: () => void;
  onGenerateAgain: () => void;
  onReset: () => void;
};

function bulletLines(summary: string): string[] {
  const lines = summary
    .split(/\r?\n/)
    .map((line) =>
      line
        .trim()
        .replace(/^[-*•]\s*/, '')
        .replace(/^\d+[.)]\s*/, ''),
    )
    .filter(Boolean);
  return lines.length > 0 ? lines : [summary];
}

function formatName(format: SummaryResponse['document']['format']): string {
  const names = {
    text: 'Plain Text',
    pdf: 'PDF',
    docx: 'DOCX',
    txt: 'TXT',
    md: 'Markdown',
  };
  return names[format];
}

function filenameFor(result: SummaryResponse): string {
  const original =
    result.document.filename?.replace(/\.[^.]+$/, '') ?? 'summary';
  const safe = original.replace(/[^a-zA-Z0-9-_]+/g, '-').replace(/^-|-$/g, '');
  return `${safe || 'summary'}-summary.txt`;
}

function extractionName(
  method: SummaryResponse['document']['extraction_method'],
): string {
  const names = {
    native: 'Embedded text',
    mixed_ocr: 'Embedded text + selective OCR',
    ocr: 'OCR',
  } as const;
  return method ? names[method] : 'Not applicable';
}

function lengthStatusName(status: SummaryResponse['length_status']): string {
  const names = {
    within_target: 'Within target',
    under_target: 'Grounded but under target',
    over_target: 'Over target',
  } as const;
  return status ? names[status] : 'Not reported';
}

function EmptyResult() {
  return (
    <div className="empty-result">
      <span className="empty-result__icon">
        <Icon name="sparkles" size={25} />
      </span>
      <h2>No summary generated yet</h2>
      <p>
        Paste at least 50 characters or upload a supported document, configure
        the summary, and select <strong>Generate Summary</strong>.
      </p>
      <div className="feature-chips">
        <span>Source-grounded keywords</span>
        <span>Zero data retention</span>
        <span>Fine-tuned DocuSense Qwen3-4B</span>
      </div>
    </div>
  );
}

export function ResultPanel({
  result,
  error,
  isSubmitting,
  onDismissError,
  onRetry,
  onGenerateAgain,
  onReset,
}: ResultPanelProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const copySummary = async () => {
    if (!result) return;
    await navigator.clipboard.writeText(result.summary);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1_600);
  };

  const downloadSummary = () => {
    if (!result) return;
    const url = URL.createObjectURL(
      new Blob([result.summary], { type: 'text/plain;charset=utf-8' }),
    );
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filenameFor(result);
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="result-pane" aria-label="Summary output">
      {error && (
        <div className="error-card" role="alert">
          <span className="error-card__icon">
            <Icon name="alert" size={19} />
          </span>
          <div className="error-card__content">
            <div className="error-card__heading">
              <strong>Summary request failed</strong>
              <span>{error.code.toUpperCase()}</span>
            </div>
            <p>{error.message}</p>
            <div className="error-card__actions">
              <button onClick={onDismissError} type="button">
                Dismiss
              </button>
              {error.retryable && (
                <button
                  className="error-card__retry"
                  disabled={isSubmitting}
                  onClick={onRetry}
                  type="button"
                >
                  <Icon name="refresh" size={14} />
                  Try again
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {!result ? (
        <EmptyResult />
      ) : (
        <div className="result-workspace">
          <article className="summary-card">
            <header className="summary-card__toolbar">
              <div className="summary-card__title">
                <span />
                <h2>Generated Summary</h2>
                <em>
                  {result.mode === 'paragraph' ? 'Paragraph' : 'Bullet Points'}
                </em>
              </div>
              <div className="summary-actions">
                <button onClick={copySummary} type="button">
                  <Icon name={copied ? 'check' : 'copy'} size={14} />
                  {copied ? 'Copied' : 'Copy summary'}
                </button>
                <button onClick={downloadSummary} type="button">
                  <Icon name="download" size={14} />
                  Download .txt
                </button>
                <button
                  className="summary-actions__accent"
                  disabled={isSubmitting}
                  onClick={onGenerateAgain}
                  type="button"
                >
                  <Icon name="refresh" size={14} />
                  Generate again
                </button>
                <button
                  className="summary-actions__reset"
                  onClick={onReset}
                  type="button"
                >
                  <Icon name="reset" size={14} />
                  Start over
                </button>
              </div>
            </header>

            <div className="summary-content">
              {result.mode === 'bullet_points' ? (
                <ul>
                  {bulletLines(result.summary).map((line, index) => (
                    <li key={`${index}-${line.slice(0, 20)}`}>{line}</li>
                  ))}
                </ul>
              ) : (
                <p>{result.summary}</p>
              )}
            </div>

            {result.quality_warnings && result.quality_warnings.length > 0 && (
              <div className="parser-warning" role="status">
                <Icon name="alert" size={16} />
                <div>
                  <strong>Quality notice:</strong>{' '}
                  {result.quality_warnings.join(' ')}
                </div>
              </div>
            )}

            <footer className="keywords-panel">
              <div className="keywords-panel__heading">
                <strong>
                  <Icon name="tag" size={14} />
                  Source-grounded keywords
                </strong>
                <span>Extracted directly from source</span>
              </div>
              <ul
                className="keyword-list"
                aria-label="Source-grounded keywords"
              >
                {result.keywords.length > 0 ? (
                  result.keywords
                    .slice(0, 10)
                    .map((keyword, index, keywords) => (
                      <li key={keyword}>
                        {keyword}
                        {index < keywords.length - 1 && (
                          <span className="visually-hidden">, </span>
                        )}
                      </li>
                    ))
                ) : (
                  <li className="keyword-list__empty">
                    No prominent keywords were extracted.
                  </li>
                )}
              </ul>
            </footer>
          </article>

          <article className="info-card">
            <h3>
              <Icon name="file" size={15} />
              Document information
            </h3>
            <dl className="info-grid">
              <div>
                <dt>Source</dt>
                <dd>
                  {result.document.source_type === 'text'
                    ? 'Pasted text'
                    : 'Uploaded file'}
                </dd>
              </div>
              {result.document.filename && (
                <div>
                  <dt>Filename</dt>
                  <dd title={result.document.filename}>
                    {result.document.filename}
                  </dd>
                </div>
              )}
              <div>
                <dt>Format</dt>
                <dd className="mono">{formatName(result.document.format)}</dd>
              </div>
              {result.document.pages !== null && (
                <div>
                  <dt>PDF page count</dt>
                  <dd className="mono">{result.document.pages} pages</dd>
                </div>
              )}
              <div>
                <dt>Extracted characters</dt>
                <dd className="mono">
                  {result.document.characters.toLocaleString()}
                </dd>
              </div>
              {result.document.extraction_method && (
                <div>
                  <dt>Text extraction</dt>
                  <dd>{extractionName(result.document.extraction_method)}</dd>
                </div>
              )}
              {result.document.ocr_pages &&
                result.document.ocr_pages.length > 0 && (
                  <div>
                    <dt>OCR pages</dt>
                    <dd className="mono">
                      {result.document.ocr_pages.join(', ')}
                    </dd>
                  </div>
                )}
            </dl>

            {result.document.warnings.length > 0 && (
              <div className="parser-warning">
                <Icon name="alert" size={16} />
                <div>
                  <strong>Parser warning:</strong>{' '}
                  {result.document.warnings.join(' ')}
                </div>
              </div>
            )}
          </article>

          <article className="details-card">
            <button
              aria-expanded={detailsOpen}
              onClick={() => setDetailsOpen((open) => !open)}
              type="button"
            >
              <span>
                <Icon name="cpu" size={16} />
                Generation details
              </span>
              <Icon
                className={detailsOpen ? 'chevron chevron--open' : 'chevron'}
                name="chevron-down"
                size={16}
              />
            </button>
            {detailsOpen && (
              <dl className="details-grid">
                <div>
                  <dt>Fine-tuned model</dt>
                  <dd className="details-grid__model">
                    DocuSense Qwen3-4B Summarizer
                  </dd>
                </div>
                <div>
                  <dt>Foundation model</dt>
                  <dd>{result.model_id}</dd>
                </div>
                <div>
                  <dt>Fine-tuning adapter</dt>
                  <dd>Evaluated QLoRA adapter v1</dd>
                </div>
                <div>
                  <dt>Requested length</dt>
                  <dd>
                    {result.length} · {LENGTH_LABELS[result.length]}
                  </dd>
                </div>
                <div>
                  <dt>Summary format</dt>
                  <dd>
                    {result.mode === 'paragraph'
                      ? 'Paragraph'
                      : 'Bullet points'}
                  </dd>
                </div>
                {result.target_word_minimum != null &&
                  result.target_word_maximum != null && (
                    <div>
                      <dt>Target word range</dt>
                      <dd>
                        {result.target_word_minimum.toLocaleString()}–
                        {result.target_word_maximum.toLocaleString()} words
                      </dd>
                    </div>
                  )}
                {result.generated_words != null && (
                  <div>
                    <dt>Generated word count</dt>
                    <dd>{result.generated_words.toLocaleString()}</dd>
                  </div>
                )}
                {result.length_status && (
                  <div>
                    <dt>Length status</dt>
                    <dd>{lengthStatusName(result.length_status)}</dd>
                  </div>
                )}
                {result.coverage_ratio != null && (
                  <div>
                    <dt>Evidence coverage</dt>
                    <dd>{Math.round(result.coverage_ratio * 100)}%</dd>
                  </div>
                )}
                {result.covered_chunks != null &&
                  result.total_chunks != null && (
                    <div>
                      <dt>Covered source chunks</dt>
                      <dd>
                        {result.covered_chunks} / {result.total_chunks}
                      </dd>
                    </div>
                  )}
                {result.repair_applied != null && (
                  <div>
                    <dt>Quality repair pass</dt>
                    <dd>
                      {result.repair_applied ? 'Applied once' : 'Not needed'}
                    </dd>
                  </div>
                )}
                <div>
                  <dt>Source token count</dt>
                  <dd>{result.source_tokens.toLocaleString()}</dd>
                </div>
                <div>
                  <dt>Generated token count</dt>
                  <dd>{result.generated_tokens.toLocaleString()}</dd>
                </div>
                {result.runtime_seconds != null && (
                  <div>
                    <dt>Model processing time</dt>
                    <dd>{result.runtime_seconds.toFixed(1)} seconds</dd>
                  </div>
                )}
                <div>
                  <dt>Chunking used</dt>
                  <dd>{result.routed_to_chunking ? 'Yes' : 'No'}</dd>
                </div>
                <div>
                  <dt>Number of chunks</dt>
                  <dd>{result.chunks}</dd>
                </div>
                <div>
                  <dt>Model output policy</dt>
                  <dd className="details-grid__policy">
                    {result.policy_decision ?? 'Not reported'}
                  </dd>
                </div>
              </dl>
            )}
          </article>
        </div>
      )}
    </section>
  );
}
