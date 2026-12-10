'use client';

import { useEffect, useRef, useState } from 'react';

import type { SummaryLength, SummaryMode } from '@/lib/summaries';

import { Icon } from './icons';

export type InputKind = 'paste' | 'upload';

const LENGTH_LABELS: Record<SummaryLength, string> = {
  1: 'Very Short',
  2: 'Short',
  3: 'Balanced',
  4: 'Detailed',
  5: 'Comprehensive',
};

const LENGTH_WORD_TARGETS: Record<SummaryLength, string> = {
  1: '60–100',
  2: '120–180',
  3: '200–280',
  4: '320–400',
  5: '450–550',
};

type SourcePanelProps = {
  inputKind: InputKind;
  text: string;
  file: File | null;
  fileError: string | null;
  mode: SummaryMode;
  length: SummaryLength;
  focus: string;
  canSubmit: boolean;
  isSubmitting: boolean;
  serviceUnavailable: boolean;
  onInputKindChange: (kind: InputKind) => void;
  onTextChange: (text: string) => void;
  onFileChange: (file: File | null) => void;
  onModeChange: (mode: SummaryMode) => void;
  onLengthChange: (length: SummaryLength) => void;
  onFocusChange: (focus: string) => void;
  onLoadSample: () => void;
  onSubmit: () => void;
};

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function fileLabel(file: File): string {
  const extension = file.name.split('.').pop();
  return extension ? extension.toUpperCase() : 'FILE';
}

export function SourcePanel({
  inputKind,
  text,
  file,
  fileError,
  mode,
  length,
  focus,
  canSubmit,
  isSubmitting,
  serviceUnavailable,
  onInputKindChange,
  onTextChange,
  onFileChange,
  onModeChange,
  onLengthChange,
  onFocusChange,
  onLoadSample,
  onSubmit,
}: SourcePanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const trimmedLength = text.trim().length;
  const textReady = trimmedLength >= 50 && text.length <= 100_000;

  useEffect(() => {
    if (!file && inputRef.current) {
      inputRef.current.value = '';
    }
  }, [file]);

  const chooseFile = () => inputRef.current?.click();
  const acceptFirstFile = (files: FileList | null) => {
    const selected = files?.item(0);
    if (selected) {
      onFileChange(selected);
    }
  };

  return (
    <section className="source-card" aria-label="Document and summary settings">
      <div className="source-tabs">
        <div
          className="tab-list"
          role="tablist"
          aria-label="Document input source"
        >
          <button
            aria-selected={inputKind === 'paste'}
            className="source-tab"
            data-active={inputKind === 'paste'}
            onClick={() => onInputKindChange('paste')}
            role="tab"
            type="button"
          >
            <Icon name="align-left" size={16} />
            Paste Text
          </button>
          <button
            aria-selected={inputKind === 'upload'}
            className="source-tab"
            data-active={inputKind === 'upload'}
            onClick={() => onInputKindChange('upload')}
            role="tab"
            type="button"
          >
            <Icon name="upload" size={16} />
            Upload Document
          </button>
        </div>
        {inputKind === 'paste' && (
          <button className="text-action" onClick={onLoadSample} type="button">
            Load sample text
          </button>
        )}
      </div>

      <div className="source-card__body">
        {inputKind === 'paste' ? (
          <div className="field-stack" role="tabpanel">
            <div className="field-heading">
              <label className="field-label" htmlFor="source-text">
                Source document content
              </label>
              {text.length > 0 && (
                <button
                  className="clear-action"
                  onClick={() => onTextChange('')}
                  type="button"
                >
                  <Icon name="x" size={14} />
                  Clear text
                </button>
              )}
            </div>
            <textarea
              className="source-textarea"
              id="source-text"
              maxLength={100_000}
              onChange={(event) => onTextChange(event.target.value)}
              placeholder="Paste the document or text you want to summarize here..."
              rows={10}
              value={text}
            />
            <div className="field-meta">
              <span data-valid={textReady}>
                {textReady
                  ? 'Valid text length — ready to summarize.'
                  : 'Minimum 50 characters required.'}
              </span>
              <span className="mono">
                {text.length.toLocaleString()} / 100,000 chars
              </span>
            </div>
          </div>
        ) : (
          <div className="field-stack" role="tabpanel">
            <input
              accept=".pdf,.docx,.txt,.md,.markdown"
              className="visually-hidden"
              id="document-file"
              onChange={(event) => acceptFirstFile(event.target.files)}
              ref={inputRef}
              type="file"
            />
            {!file ? (
              <button
                className="drop-zone"
                data-dragging={isDragging}
                onClick={chooseFile}
                onDragEnter={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDragOver={(event) => event.preventDefault()}
                onDrop={(event) => {
                  event.preventDefault();
                  setIsDragging(false);
                  acceptFirstFile(event.dataTransfer.files);
                }}
                type="button"
              >
                <span className="drop-zone__icon">
                  <Icon name="upload" size={22} />
                </span>
                <strong>
                  Drag &amp; drop your document here, or <u>browse files</u>
                </strong>
                <span>
                  PDF, DOCX, TXT, MD, MARKDOWN · Max 10 MiB · PDF max 30 pages
                </span>
              </button>
            ) : (
              <div className="file-card">
                <div className="file-card__main">
                  <span className="file-card__icon">
                    <Icon name="file-check" size={18} />
                  </span>
                  <div className="file-card__copy">
                    <strong title={file.name}>{file.name}</strong>
                    <div>
                      <span className="file-type">{fileLabel(file)}</span>
                      <span className="mono">{formatBytes(file.size)}</span>
                    </div>
                  </div>
                  <div className="file-card__actions">
                    <button
                      className="small-button"
                      onClick={chooseFile}
                      type="button"
                    >
                      Replace
                    </button>
                    <button
                      aria-label="Remove file"
                      className="icon-button icon-button--danger"
                      onClick={() => onFileChange(null)}
                      type="button"
                    >
                      <Icon name="trash" size={15} />
                    </button>
                  </div>
                </div>
                <div
                  className="validation-note"
                  data-error={Boolean(fileError)}
                >
                  <Icon name={fileError ? 'alert' : 'check'} size={16} />
                  <span>
                    {fileError ?? 'File validated and ready for extraction.'}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        <div className="privacy-note">
          <Icon name="shield" size={17} />
          <p>
            Your document is processed only to generate the summary. Documents
            and extracted content are not saved.
          </p>
        </div>

        <div className="divider" />

        <div className="control-grid">
          <fieldset className="field-stack field-stack--compact">
            <legend className="field-label">Summary mode</legend>
            <div className="segmented-control">
              <button
                aria-pressed={mode === 'paragraph'}
                data-active={mode === 'paragraph'}
                onClick={() => onModeChange('paragraph')}
                type="button"
              >
                <Icon name="align-left" size={15} />
                Paragraph
              </button>
              <button
                aria-pressed={mode === 'bullet_points'}
                data-active={mode === 'bullet_points'}
                onClick={() => onModeChange('bullet_points')}
                type="button"
              >
                <Icon name="list" size={15} />
                Bullet Points
              </button>
            </div>
          </fieldset>
        </div>

        <div className="field-stack length-control">
          <div className="field-heading">
            <label className="field-label" htmlFor="summary-length">
              Summary length
            </label>
            <span className="length-badge">
              {length}. {LENGTH_LABELS[length]}
            </span>
          </div>
          <input
            aria-valuetext={LENGTH_LABELS[length]}
            className="length-slider"
            id="summary-length"
            max="5"
            min="1"
            onChange={(event) =>
              onLengthChange(Number(event.target.value) as SummaryLength)
            }
            step="1"
            type="range"
            value={length}
          />
          <div className="length-labels" aria-hidden="true">
            {Object.entries(LENGTH_LABELS).map(([step, label]) => (
              <span
                data-active={Number(step) === length}
                key={step}
                onClick={() => onLengthChange(Number(step) as SummaryLength)}
              >
                {label}
              </span>
            ))}
          </div>
          <p className="field-help">
            Targets {LENGTH_WORD_TARGETS[length]} words for sufficiently long
            sources; shorter documents scale down automatically to avoid filler.
          </p>
        </div>

        <div className="field-stack">
          <div className="field-heading">
            <label className="field-label" htmlFor="summary-focus">
              Optional focus <em>(optional)</em>
            </label>
            <span className="counter">
              {focus.length.toLocaleString()} / 2,000
            </span>
          </div>
          <input
            className="text-input"
            id="summary-focus"
            maxLength={2_000}
            onChange={(event) => onFocusChange(event.target.value)}
            placeholder="Focus on decisions, deadlines, and assigned responsibilities."
            type="text"
            value={focus}
          />
          <p className="field-help">
            Guides summary emphasis only; it does not provide document Q&amp;A.
          </p>
        </div>

        <div className="submit-stack">
          <button
            className="primary-button"
            disabled={!canSubmit || isSubmitting || serviceUnavailable}
            onClick={onSubmit}
            type="button"
          >
            {isSubmitting ? (
              <span className="spinner" />
            ) : (
              <Icon name="sparkles" size={17} />
            )}
            {isSubmitting ? 'Generating summary…' : 'Generate Summary'}
          </button>

          {serviceUnavailable && !isSubmitting && (
            <div className="inline-notice" role="status">
              <Icon name="info" size={16} />
              The API is unavailable. Use the service status button to check
              again.
            </div>
          )}

          {isSubmitting && (
            <div className="processing-card" aria-live="polite" role="status">
              <div>
                <span className="spinner spinner--brand" />
                <strong>
                  Processing the source and generating your summary…
                </strong>
              </div>
              <span>
                No synthetic percentage is shown. A sleeping ZeroGPU worker can
                take longer to start.
              </span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
