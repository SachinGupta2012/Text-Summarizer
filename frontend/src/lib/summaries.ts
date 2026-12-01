export type SummaryMode = 'paragraph' | 'bullet_points';
export type SummaryLength = 1 | 2 | 3 | 4 | 5;

export type DocumentMetadata = {
  source_type: 'text' | 'file';
  filename: string | null;
  format: 'text' | 'pdf' | 'docx' | 'txt' | 'md';
  pages: number | null;
  characters: number;
  warnings: string[];
  extraction_method?: 'native' | 'mixed_ocr' | 'ocr' | null;
  ocr_pages?: number[];
};

export type SummaryResponse = {
  summary: string;
  model_id: string;
  source_tokens: number;
  generated_tokens: number;
  routed_to_chunking: boolean;
  chunks: number;
  policy_decision: string | null;
  mode: SummaryMode;
  length: SummaryLength;
  generated_words?: number | null;
  target_word_minimum?: number | null;
  target_word_maximum?: number | null;
  length_status?: 'within_target' | 'under_target' | 'over_target' | null;
  repair_applied?: boolean | null;
  coverage_ratio?: number | null;
  covered_chunks?: number | null;
  total_chunks?: number | null;
  quality_warnings?: string[];
  runtime_seconds?: number | null;
  stage_timings?: Record<string, number>;
  keywords: string[];
  document: DocumentMetadata;
};

export type SummaryOptions = {
  focus: string | null;
  mode: SummaryMode;
  length: SummaryLength;
};

export type TextSummaryRequest = SummaryOptions & {
  text: string;
};

export class SummaryApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryable: boolean;

  constructor(message: string, status: number, code: string) {
    super(message);
    this.name = 'SummaryApiError';
    this.status = status;
    this.code = code;
    this.retryable = status === 0 || status === 502 || status === 503;
  }
}

function apiBaseUrl(): string {
  return (process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000').replace(
    /\/$/,
    '',
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object';
}

function isSummaryResponse(value: unknown): value is SummaryResponse {
  if (!isRecord(value) || !isRecord(value.document)) {
    return false;
  }

  return (
    typeof value.summary === 'string' &&
    typeof value.model_id === 'string' &&
    typeof value.source_tokens === 'number' &&
    typeof value.generated_tokens === 'number' &&
    typeof value.routed_to_chunking === 'boolean' &&
    typeof value.chunks === 'number' &&
    (value.policy_decision === null ||
      typeof value.policy_decision === 'string') &&
    (value.mode === 'paragraph' || value.mode === 'bullet_points') &&
    typeof value.length === 'number' &&
    (value.generated_words === undefined ||
      value.generated_words === null ||
      typeof value.generated_words === 'number') &&
    (value.target_word_minimum === undefined ||
      value.target_word_minimum === null ||
      typeof value.target_word_minimum === 'number') &&
    (value.target_word_maximum === undefined ||
      value.target_word_maximum === null ||
      typeof value.target_word_maximum === 'number') &&
    (value.length_status === undefined ||
      value.length_status === null ||
      value.length_status === 'within_target' ||
      value.length_status === 'under_target' ||
      value.length_status === 'over_target') &&
    (value.repair_applied === undefined ||
      value.repair_applied === null ||
      typeof value.repair_applied === 'boolean') &&
    (value.coverage_ratio === undefined ||
      value.coverage_ratio === null ||
      typeof value.coverage_ratio === 'number') &&
    (value.covered_chunks === undefined ||
      value.covered_chunks === null ||
      typeof value.covered_chunks === 'number') &&
    (value.total_chunks === undefined ||
      value.total_chunks === null ||
      typeof value.total_chunks === 'number') &&
    (value.quality_warnings === undefined ||
      (Array.isArray(value.quality_warnings) &&
        value.quality_warnings.every(
          (warning) => typeof warning === 'string',
        ))) &&
    (value.runtime_seconds === undefined ||
      value.runtime_seconds === null ||
      typeof value.runtime_seconds === 'number') &&
    (value.stage_timings === undefined ||
      (isRecord(value.stage_timings) &&
        Object.values(value.stage_timings).every(
          (seconds) => typeof seconds === 'number',
        ))) &&
    Array.isArray(value.keywords) &&
    value.keywords.every((keyword) => typeof keyword === 'string') &&
    (value.document.source_type === 'text' ||
      value.document.source_type === 'file') &&
    typeof value.document.format === 'string' &&
    typeof value.document.characters === 'number' &&
    Array.isArray(value.document.warnings) &&
    (value.document.extraction_method === undefined ||
      value.document.extraction_method === null ||
      value.document.extraction_method === 'native' ||
      value.document.extraction_method === 'mixed_ocr' ||
      value.document.extraction_method === 'ocr') &&
    (value.document.ocr_pages === undefined ||
      (Array.isArray(value.document.ocr_pages) &&
        value.document.ocr_pages.every((page) => typeof page === 'number')))
  );
}

function messageForStatus(status: number): string {
  switch (status) {
    case 413:
      return 'The selected document is larger than the 10 MiB upload limit.';
    case 415:
      return 'This file type is not supported. Choose PDF, DOCX, TXT, or Markdown.';
    case 422:
      return 'The document could not be read. Check that it is not encrypted, scanned, or corrupted.';
    case 502:
      return 'The inference service returned an error while generating the summary.';
    case 503:
      return 'The inference service is busy or temporarily unavailable. Please retry shortly.';
    default:
      return 'The summary request could not be completed.';
  }
}

async function responseError(response: Response): Promise<SummaryApiError> {
  let message = messageForStatus(response.status);
  let code = `http_${response.status}`;

  try {
    const payload: unknown = await response.json();
    if (isRecord(payload)) {
      const detail = payload.detail;
      if (typeof detail === 'string') {
        message = detail;
      } else if (isRecord(detail)) {
        if (typeof detail.message === 'string') {
          message = detail.message;
        }
        if (typeof detail.code === 'string') {
          code = detail.code;
        }
      } else if (Array.isArray(detail) && detail.length > 0) {
        const first = detail[0];
        if (isRecord(first) && typeof first.msg === 'string') {
          message = first.msg;
        }
      }
    }
  } catch {
    // Fall back to the status-specific message for non-JSON gateway errors.
  }

  return new SummaryApiError(message, response.status, code);
}

async function parseSummaryResponse(
  response: Response,
): Promise<SummaryResponse> {
  if (!response.ok) {
    throw await responseError(response);
  }

  const payload: unknown = await response.json();
  if (!isSummaryResponse(payload)) {
    throw new SummaryApiError(
      'The API returned an unexpected summary response.',
      502,
      'invalid_response',
    );
  }
  return payload;
}

function networkError(error: unknown): never {
  if (error instanceof SummaryApiError) {
    throw error;
  }
  throw new SummaryApiError(
    'The API could not be reached. Check the service status and try again.',
    0,
    'network_error',
  );
}

export async function summarizeText(
  request: TextSummaryRequest,
  fetcher: typeof fetch = fetch,
): Promise<SummaryResponse> {
  try {
    const response = await fetcher(`${apiBaseUrl()}/v1/summaries`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return await parseSummaryResponse(response);
  } catch (error) {
    return networkError(error);
  }
}

export async function summarizeFile(
  file: File,
  options: SummaryOptions,
  fetcher: typeof fetch = fetch,
): Promise<SummaryResponse> {
  const form = new FormData();
  form.set('file', file);
  form.set('mode', options.mode);
  form.set('length', String(options.length));
  if (options.focus) {
    form.set('focus', options.focus);
  }

  try {
    const response = await fetcher(`${apiBaseUrl()}/v1/summaries/file`, {
      method: 'POST',
      body: form,
    });
    return await parseSummaryResponse(response);
  } catch (error) {
    return networkError(error);
  }
}

export async function checkApiReadiness(
  fetcher: typeof fetch = fetch,
): Promise<boolean> {
  try {
    const response = await fetcher(`${apiBaseUrl()}/health/ready`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(5_000),
    });
    return response.ok;
  } catch {
    return false;
  }
}
