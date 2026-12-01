import { beforeEach, describe, expect, it, vi } from 'vitest';

import {
  summarizeFile,
  summarizeText,
  SummaryApiError,
  type SummaryResponse,
} from './summaries';

const RESPONSE: SummaryResponse = {
  summary: 'A concise summary.',
  model_id: 'Qwen/Qwen3-4B-Instruct-2507',
  source_tokens: 100,
  generated_tokens: 20,
  routed_to_chunking: false,
  chunks: 1,
  policy_decision: 'extended_limit',
  mode: 'paragraph',
  length: 3,
  generated_words: 220,
  target_word_minimum: 200,
  target_word_maximum: 280,
  length_status: 'within_target',
  repair_applied: false,
  coverage_ratio: 1,
  covered_chunks: 1,
  total_chunks: 1,
  quality_warnings: [],
  keywords: ['summary'],
  document: {
    source_type: 'text',
    filename: null,
    format: 'text',
    pages: null,
    characters: 75,
    warnings: [],
    extraction_method: null,
    ocr_pages: [],
  },
};

describe('summary API client', () => {
  beforeEach(() => {
    process.env.NEXT_PUBLIC_API_URL = 'https://api.example.com/';
  });

  it('posts a typed text summary request', async () => {
    const fetcher = vi
      .fn<typeof fetch>()
      .mockResolvedValue(
        new Response(JSON.stringify(RESPONSE), { status: 200 }),
      );

    await expect(
      summarizeText(
        {
          text: 'A'.repeat(75),
          focus: null,
          mode: 'paragraph',
          length: 3,
        },
        fetcher,
      ),
    ).resolves.toEqual(RESPONSE);

    expect(fetcher).toHaveBeenCalledWith(
      'https://api.example.com/v1/summaries',
      expect.objectContaining({ method: 'POST' }),
    );
  });

  it('posts uploaded files as multipart form data', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          ...RESPONSE,
          document: {
            ...RESPONSE.document,
            source_type: 'file',
            filename: 'report.txt',
            format: 'txt',
          },
        }),
        { status: 200 },
      ),
    );

    await summarizeFile(
      new File(['A'.repeat(75)], 'report.txt', { type: 'text/plain' }),
      {
        focus: 'deadlines',
        mode: 'bullet_points',
        length: 2,
      },
      fetcher,
    );

    const request = fetcher.mock.calls[0]?.[1];
    expect(request?.body).toBeInstanceOf(FormData);
    expect((request?.body as FormData).get('mode')).toBe('bullet_points');
  });

  it('preserves structured document errors', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: { code: 'encrypted_pdf', message: 'The PDF is encrypted.' },
        }),
        { status: 422 },
      ),
    );

    const promise = summarizeText(
      {
        text: 'A'.repeat(75),
        focus: null,
        mode: 'paragraph',
        length: 3,
      },
      fetcher,
    );

    await expect(promise).rejects.toMatchObject<Partial<SummaryApiError>>({
      name: 'SummaryApiError',
      status: 422,
      code: 'encrypted_pdf',
      message: 'The PDF is encrypted.',
      retryable: false,
    });
  });
});
