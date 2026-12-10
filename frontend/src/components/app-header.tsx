import { Icon } from './icons';

export type ServiceState = 'available' | 'checking' | 'unavailable';

const SERVICE_LABELS: Record<ServiceState, string> = {
  available: 'Service available',
  checking: 'Checking service',
  unavailable: 'Service unavailable',
};

type AppHeaderProps = {
  serviceState: ServiceState;
  onRefresh: () => void;
};

export function AppHeader({ serviceState, onRefresh }: AppHeaderProps) {
  return (
    <header className="app-header">
      <div className="app-header__inner">
        <div className="brand">
          <div className="brand__mark">
            <Icon name="file-text" size={20} />
          </div>
          <div className="brand__copy">
            <strong>DocuSense AI</strong>
            <span>Enterprise Document Summarizer</span>
          </div>
        </div>

        <button
          className="service-pill"
          data-state={serviceState}
          onClick={onRefresh}
          title="Check API readiness"
          type="button"
        >
          <span className="service-pill__dot" />
          <span>{SERVICE_LABELS[serviceState]}</span>
          <Icon name="refresh" size={13} />
        </button>
      </div>
    </header>
  );
}
