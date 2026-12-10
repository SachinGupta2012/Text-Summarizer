import { SummarizerWorkspace } from '@/components/summarizer-workspace';
import { fetchApiHealth } from '@/lib/api-health';

export const dynamic = 'force-dynamic';

export default async function Home() {
  const health = await fetchApiHealth();
  return <SummarizerWorkspace initialApiReady={Boolean(health)} />;
}
