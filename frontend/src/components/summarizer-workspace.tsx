'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';

import {
  checkApiReadiness,
  summarizeFile,
  summarizeText,
  SummaryApiError,
  type SummaryLength,
  type SummaryMode,
  type SummaryResponse,
} from '@/lib/summaries';

import { AppHeader, type ServiceState } from './app-header';
import { ResultPanel } from './result-panel';
import { SourcePanel, type InputKind } from './source-panel';

const MAX_UPLOAD_MIB = 4;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MIB * 1024 * 1024;
const SUPPORTED_EXTENSIONS = new Set(['pdf', 'docx', 'txt', 'md', 'markdown']);

const SAMPLE_TEXT = `The city council approved a new public transport plan on Tuesday after a six-week consultation with residents and transit operators. The plan adds twenty electric buses, creates three new routes connecting underserved neighborhoods, and increases service during peak hours. Implementation will begin in January and is expected to finish within eighteen months. The council allocated twelve million dollars to the project and will publish progress reports every three months. Officials said the program should reduce commute times, lower emissions, and improve access to hospitals, schools, and employment centers.`;

function fileValidation(file: File | null): string | null {
  if (!file) return null;
  if (file.size > MAX_UPLOAD_BYTES) {
    return `This file exceeds the ${MAX_UPLOAD_MIB} MiB upload limit.`;
  }
  const extension = file.name.split('.').pop()?.toLowerCase() ?? '';
  if (!SUPPORTED_EXTENSIONS.has(extension)) {
    return 'Choose a PDF, DOCX, TXT, MD, or MARKDOWN file.';
  }
  return null;
}

type SummarizerWorkspaceProps = {
  initialApiReady: boolean;
};

export function SummarizerWorkspace({
  initialApiReady,
}: SummarizerWorkspaceProps) {
  const [inputKind, setInputKind] = useState<InputKind>('paste');
  const [text, setText] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<SummaryMode>('paragraph');
  const [length, setLength] = useState<SummaryLength>(3);
  const [focus, setFocus] = useState('');
  const [result, setResult] = useState<SummaryResponse | null>(null);
  const [error, setError] = useState<SummaryApiError | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [serviceState, setServiceState] = useState<ServiceState>(
    initialApiReady ? 'available' : 'checking',
  );

  const activeFileError = useMemo(() => fileValidation(file), [file]);
  const textIsValid = text.trim().length >= 50 && text.length <= 100_000;
  const fileIsValid = Boolean(file) && !activeFileError;
  const canSubmit = inputKind === 'paste' ? textIsValid : fileIsValid;

  const checkService = useCallback(async () => {
    setServiceState('checking');
    const ready = await checkApiReadiness();
    setServiceState(ready ? 'available' : 'unavailable');
  }, []);

  useEffect(() => {
    const initialCheck = window.setTimeout(() => void checkService(), 0);
    const interval = window.setInterval(() => void checkService(), 30_000);
    return () => {
      window.clearTimeout(initialCheck);
      window.clearInterval(interval);
    };
  }, [checkService]);

  const submit = useCallback(async () => {
    if (!canSubmit || isSubmitting) return;

    setError(null);
    setIsSubmitting(true);
    const options = {
      focus: focus.trim() || null,
      mode,
      length,
    };

    try {
      const nextResult =
        inputKind === 'paste'
          ? await summarizeText({ text, ...options })
          : await summarizeFile(file as File, options);
      setResult(nextResult);
      setServiceState('available');
    } catch (caught) {
      const nextError =
        caught instanceof SummaryApiError
          ? caught
          : new SummaryApiError(
              'An unexpected browser error interrupted the request.',
              0,
              'browser_error',
            );
      setError(nextError);
      if (nextError.status === 0 || nextError.status === 503) {
        setServiceState('unavailable');
      }
    } finally {
      setIsSubmitting(false);
    }
  }, [canSubmit, file, focus, inputKind, isSubmitting, length, mode, text]);

  const reset = () => {
    setInputKind('paste');
    setText('');
    setFile(null);
    setMode('paragraph');
    setLength(3);
    setFocus('');
    setResult(null);
    setError(null);
  };

  return (
    <div className="app-shell">
      <AppHeader
        serviceState={serviceState}
        onRefresh={() => void checkService()}
      />

      <main className="workspace">
        <div className="workspace-grid">
          <SourcePanel
            canSubmit={canSubmit}
            file={file}
            fileError={activeFileError}
            focus={focus}
            inputKind={inputKind}
            isSubmitting={isSubmitting}
            length={length}
            mode={mode}
            onFileChange={(nextFile) => {
              setFile(nextFile);
              setError(null);
            }}
            onFocusChange={setFocus}
            onInputKindChange={(kind) => {
              setInputKind(kind);
              setError(null);
            }}
            onLengthChange={setLength}
            onLoadSample={() => {
              setInputKind('paste');
              setText(SAMPLE_TEXT);
              setError(null);
            }}
            onModeChange={setMode}
            onSubmit={() => void submit()}
            onTextChange={(nextText) => {
              setText(nextText);
              setError(null);
            }}
            serviceUnavailable={serviceState === 'unavailable'}
            text={text}
          />

          <ResultPanel
            error={error}
            isSubmitting={isSubmitting}
            onDismissError={() => setError(null)}
            onGenerateAgain={() => void submit()}
            onReset={reset}
            onRetry={() => {
              void checkService();
              void submit();
            }}
            result={result}
          />
        </div>
      </main>
    </div>
  );
}
