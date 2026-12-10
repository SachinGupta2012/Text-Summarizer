import type { Metadata } from 'next';
import type { ReactNode } from 'react';

import './globals.css';

export const metadata: Metadata = {
  title: 'DocuSense AI — Document Summarizer',
  description:
    'Create accurate, source-grounded abstractive summaries with the fine-tuned DocuSense Qwen3 model.',
};

export default function RootLayout({
  children,
}: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
